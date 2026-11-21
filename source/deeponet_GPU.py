import os

import scipy.io

import numpy as onp
import jax
import jax.numpy as np
from jax import random, grad, vmap, jit, device_put
from jax.example_libraries import optimizers
from jax.nn import selu
from jax.flatten_util import ravel_pytree
from jax.scipy.special import i0

# for KAN
#from jaxkan.KAN import KAN
from flax import nnx
import optax
import orbax.checkpoint as ocp


import itertools
from functools import partial
from torch.utils import data
from tqdm import trange
import pandas as pd
# new
import pickle



######################################################################
#######################  Standard DeepONets ##########################
######################################################################

############  Check if GPU is available  ############
print("JAX devices:", jax.devices())
for d in jax.devices():
    print(f"Device: {d}, platform={d.platform}, kind={d.device_kind}")
#######################################################


class DataGenerator(data.Dataset):
    def __init__(self, u, y, s, w, batch_size = 10):
        # conver to numpy / tensors immediately to ensure that they stay on CPU
        self.u = onp.array(u) # y values for the branch
        self.y = onp.array(y) # x values for the trunk
        self.s = onp.array(s) # only kept in the DataGenerator for the loss function, this is true EXAFS
        self.w = onp.array(w) # weights for the loss function, all ones
        self.N = self.u.shape[0] 
        #print(f"DataGenerator: total number of samples: {self.N}")
        self.batch_size = batch_size
        #print(f"DataGenerator: batch size: {self.batch_size}")

    def __len__(self):  
        # Denotes the number of batches per epoch
        # Note: batches are randomly sampled, not a true partitioning of the data
        return self.N #int(onp.floor(self.N / self.batch_size)) # total number of samples divided by batch size
    
    def __getitem__(self, index): # index is provided by the DataLoader
        # Return individual samples as numpy arrays
        # The DataLoader will automatically batch these into
        # numpy-like sutrctures 
        #idx = onp.random.choice(self.N, self.batch_size, replace=False) # randomly select indices for the batch, self.N is total number of samples
        'Generates data containing batch_size samples'
        s = self.s[index,:,:] #the third dimension is used later
        # for predictions. being able to select the right one
        #print(f"DataGenerator: s shape: {s.shape}")
        y = self.y[index,:,:]
        #print(f"DataGenerator: y shape: {y.shape}")
        u = self.u[index,:,:]
        #print(f"DataGenerator: u shape: {u.shape}")
        w = self.w[index,:,:]
        #print(f"DataGenerator: w shape: {w.shape}")
        # Construct batch
        inputs = (u, y, w)
        outputs = (s)
        #outputs = (s, fft)
        return inputs, outputs
  


#####
# Making the neural networks into nnx.Modules
#####
def xavier_init_j(key, d_in, d_out):
    """
    Xavier initialization for weights and biases.
    Args:
        key: JAX random key for initialization.
        d_in: Input dimension.
        d_out: Output dimension.
    Returns:    
        W: Initialized weights.
        b: Initialized biases.
    """
    glorot_stddev = 1. / np.sqrt((d_in + d_out) / 2.)
    W = glorot_stddev * random.normal(key, (d_in, d_out))
    b = np.zeros(d_out)
    return W, b

class DenseLayer(nnx.Module):
    # This is called a DenseLayer because it represents a fully connected layer in a neural network.
    # In a dense layer, every neuron in the layer is connected to every neuron in the previous layer.
    # The layer performs a linear transformation followed by an activation function.
    # This is a common name for fully connected layers in neural networks.

    """
    A dense layer with Xavier initialization and SELU activation.
    Args:
        key: JAX random key for initialization.
        d_in: Input dimension.
        d_out: Output dimension.
        activation: Activation function (default is SELU).
    """
    def __init__(self, key, d_in, d_out, activation=selu):
        W, b = xavier_init_j(key, d_in, d_out)
        self.W = nnx.Param(W)
        self.b = nnx.Param(b)
        self.activation = activation

    def __call__(self, x):
        return self.activation(np.dot(x, self.W.value) + self.b.value)
    
class MLP(nnx.Module): 
    def __init__(self, key, layers, activation=selu):
        """
        A multi-layer perceptron (MLP) with Xavier initialization and SELU activation.
        Args:
            key: JAX random key for initialization.
            layers: List of layer sizes.
            activation: Activation function (default is SELU).
        """
        assert len(layers) > 1, "MLP must have at least one hidden layer."
        keys = random.split(key, len(layers)-1) # Split the key for each layer
                                                # len(layers)-1 because the 
                                                # last layer is the output layer using dimension
                                                # from the layers list
                                                # with no activation
        # Create a list of DenseLayer instances for each layer
        self.layers = [DenseLayer(key, d_in, d_out, activation)
                       for key, d_in, d_out in zip(keys,
                                                   layers[:-1], layers[1:])] # Create layers using the DenseLayer class
                                                                             # pulls dimensions from the 
                                                                             # layers list, they are offset so 
                                                                             # the d_in and d_out are correct

    def __call__(self, x):
        """
        Builds the MLP by passing the input through each layer.
        Args:   
            x: Input data.
        Returns:
            Output of the MLP. e.g. 
            self.layers = [DenseLayer(...), DenseLayer(...), ..., DenseLayer(...)]
            does the forward pass with x, the input data. Recall that DenseLayer has
            a return of the activation function applied to the linear transformation.
        """
        for layer in self.layers:
            x = layer(x)
        return x

class ModifiedDeepONet(nnx.Module):
    def __init__(self, key, branch_layers, trunk_layers, activation=selu):
        """
        A modified DeepONet with separate branch and trunk networks.
        Args:
            key: JAX random key for initialization.
            branch_layers: List of layer sizes for the branch network.
            trunk_layers: List of layer sizes for the trunk network.
            activation: Activation function (default is SELU).
        """
        key1, key2, key3, key4= random.split(key, 4)

        self.branch = MLP(key1, branch_layers, activation) # branch network using MLP class
        self.trunk = MLP(key2, trunk_layers, activation)   # trunk network MLP class

        # parmas for the first layer: going from (1,100) - >(1, 200) latent space for XANES
        U1, b1 = xavier_init_j(key3, branch_layers[0], branch_layers[1])
        # params for the second layer: going from (326,1) -> (1, 200) latent space for EXAFS
        U2, b2 = xavier_init_j(key4, trunk_layers[0], trunk_layers[1])
        self.U1 = nnx.Param(U1)
        self.b1 = nnx.Param(b1)
        self.U2 = nnx.Param(U2)
        self.b2 = nnx.Param(b2) 
        self.activation = activation

    def __call__(self, u, y): #like the old apply function, now model(u,y)
        """
        Applies the modified DeepONet to the inputs u and y.
        Args:
            u: Input data for the branch network.
            y: Input data for the trunk network.
        Returns:
            Output of the modified DeepONet.
        """
        # encode the inputs using the branch and trunk networks
        # ensure y values are one at a time.

        #print(f"u shape: {u.shape}, y shape: {y.shape}")
        U = self.activation(np.dot(u, self.U1.value) + self.b1.value)
        V = self.activation(np.dot(y, self.U2.value) + self.b2.value)

        u_b = u # branch input -> change across layers
        y_t = y # trunk input  -> change across layers
        
        
        for b_layer, t_layer in zip(self.branch.layers[:-1]
                                   ,self.trunk.layers[:-1]): 
            B = b_layer(u_b) # comes from the call function to conduct dot product with u_b, W +b
            #print(f"B shape: {B.shape}")
            T = t_layer(y_t) # comes from the call function to conduct dot product with y_t, W +b
            #print(f"T shape: {T.shape}")

            u_b = B # update the branch input
            y_t = T # update the trunk input
            
            # combine the outputs of the branch and trunk networks
            u_b = np.multiply(B, U) + np.multiply(1 - B, V)
            y_t = np.multiply(T, U) + np.multiply(1 - T, V)

        # last layer of the branch and trunk networks
        # final layer does not have an activation function
        b_layer = self.branch.layers[-1]
        t_layer = self.trunk.layers[-1]
        B_out = np.dot(u_b, b_layer.W.value) + b_layer.b.value
        T_out = np.dot(y_t, t_layer.W.value) + t_layer.b.value

        # combine the outputs of the branch and trunk networks
        outputs = np.sum(B_out * T_out, axis = 1, keepdims= True) # shape: (batch_size, 1)
        #outputs = np.sum(B*T, axis =1) # why did i have this before?
        outputs = np.reshape(outputs, (outputs.shape[0], -1))
        #print(f"outputs shape: {outputs.shape}")
        return outputs 

            


class DeepONet(nnx.Module):
    def __init__(self, key, branch_layers, trunk_layers, 
                 loss_type = 'mse',
                 activation=selu,
                 n_fft = 2**11,
                 k_cutoff=12.0,
                 kmin=2.0,
                 kmax=10.5,
                 dk=3.0):
        """
        A DeepONet with separate branch and trunk networks.
        Args:   
            key: JAX random key for initialization.
            branch_layers: List of layer sizes for the branch network.
            trunk_layers: List of layer sizes for the trunk network.
            activation: Activation function (default is SELU).
            n_fft: Number of points for FFT (default is 2048).
            k_cutoff: Cutoff for k-space in EXAFS (default is 12.0).
            kmin: Minimum k value for EXAFS (default is 2.0).
            kmax: Maximum k value for EXAFS (default is 12.0).
            dk: for kb_windowing in EXAFS (default is 3.0).
            beta: for kb_windowing in EXAFS (default is 6.0).
        Initializes the branch and trunk networks using MLP and the Optimization parameters.
        """

        if branch_layers[-1] != trunk_layers[-1]:
            raise ValueError("Branch and trunk layers must have the same output dimension.")
        
        model = ModifiedDeepONet(key, branch_layers, trunk_layers, activation)
        self.model = model
        
        schedule = optax.exponential_decay(
            init_value=5e-5,  # Initial learning rate
            transition_steps=2000, #2000,  # Number of steps before decay
            decay_rate=0.99,  # Decay rate
            staircase=False  # Whether to decay in a staircase fashion
        )

        optimizer = nnx.Optimizer(model, optax.adam(learning_rate=schedule)) 
        self.optimizer = optimizer

        self.loss_training_log = []
        self.loss_testing_log = []

        self.loss_type = loss_type
        print(f"Initialized DeepONet with loss type: {self.loss_type}")
        if self.loss_type == 'fft_mse':
            print(f"DeepONet initialized with FFT MSE loss. n_fft: {n_fft}, k_cutoff: {k_cutoff}, kmin: {kmin}, kmax: {kmax}, dk: {dk}") #, beta: {beta}")
        self.n_fft = n_fft
        self.k_cutoff = k_cutoff
        self.kmin = kmin
        self.kmax = kmax
        self.dk = dk


        print(f"DeepONet initialized")


    def kb_window(self, k, kmin, kmax, dk):
        """
        Create a Kaiser-Bessel window for EXAFS k-space (Vectorized for JAX).
        Args:
            k: Array of k values (shape: (E_lim,)).
            kmin: Minimum k value for the window.
            kmax: Maximum k value for the window.
            dk: Width of the tapering region.
        Returns:
            w: Kaiser-Bessel window values corresponding to k (shape: (E_lim,)). 
        """

        x_start = kmin - dk/2.
        x_end = kmax + dk/2.

        x0 = (x_end + x_start) / 2.
        full_width = x_end - x_start

        arg_inner = 1.0 - 4.0 * ((k-x0)**2 / full_width**2)
        a = np.sqrt(np.clip(arg_inner, 0.0, None)) # clip to avoid NaNs in gradients

        num = i0(a * dk) - 1.
        den = i0(dk) - 1.

        w = num/den

        return w
    
    def kb_window_larch(self, x, xmin, xmax, dx, dx2=None):
        """
        Kaiser-Bessel window function as implemented in Larch.
        Args:
            x: Array of x values (shape: (E_lim,)).
            xmin: Minimum x value for the window.
            xmax: Maximum x value for the window.
            dx: Width of the tapering region.
            dx2: Optional second width for asymmetric tapering (not used here).

        Returns:
            w: Kaiser-Bessel window values corresponding to x (shape: (E_lim,)).
        """
        #print(f"kb_window_larch called with k shape: {x.shape}, kmin: {xmin}, kmax: {xmax}, dk: {dx}")
    
        dx1 = dx
        if dx2 is None:
            dx2 = dx1

        #1. Get batch wise min and max (Batch, 1, 1) for broadcasting
        x_min_val = np.min(x, axis=1, keepdims=True) # shape: (Batch, 1, 1)
        x_max_val = np.max(x, axis=1, keepdims=True) # shape: (Batch, 1, 1)
        #print(f"kb_window_larch: x_min_val: {x_min_val}, x_max_val: {x_max_val}")

        if xmin is None: xmin = x_min_val
        if xmax is None: xmax = x_max_val
        #print(f"kb_window_larch: xmin: {xmin}, xmax: {xmax}")

        #2. Vectorize the step size calculation across the batch dimension
        seq_len = x.shape[1] # length of the sequence dimension (E_lim)
        x_start = x[:,0:1, :] # shape: (Batch, 1, 1)
        x_end = x[:, -1:, :] # shape: (Batch, 1, 1)

        xstep = (x_end - x_start) / (seq_len - 1) # shape: (Batch, 1, 1) 
        #print(f"kb_window_larch: xtep calculated as {xstep}")

        # Use np.where 
        xstep = np.where(np.logical_or(xstep < 0, np.isnan(xstep)), 1.e-3, xstep) # replace negative or NaN values with 1e-3
        xeps = 1.e-4 * xstep

        #3. Replace max/min with jax maximum and minimum functions to ensure compatibility with JAX's JIT compilation and automatic differentiation
        x1 = np.maximum(x_min_val, xmin - dx1/2.0) # shape: (Batch, 1, 1)
        x2 = xmin + dx1/2.0 + xeps # shape: (Batch, 1, 1)
        x3 = xmax - dx2/2.0 - xeps # shape: (Batch, 1, 1)
        x4 = np.minimum(x_max_val, xmax + dx2/2.0) # shape: (Batch, 1, 1)
        #print(f"kb_window_larch: x1 shape: {x1.shape}, x2 shape: {x2.shape}, x3 shape: {x3.shape}, x4 shape: {x4.shape}")

        #4. Vectorized index calculation 
        def asint(val):
            #return int((val+xeps)/xstep) # convert a value to an integer index based on the step size and a small epsilon to avoid floating point issues
            return np.floor((val - x_start + xeps)/xstep).astype(np.int32) # convert a value to an integer index based on the step size and a small epsilon to avoid floating point issues, using floor to ensure we get the correct index for values that are exactly on the boundary
        
        i1, i2, i3, i4 = asint(x1), asint(x2), asint(x3), asint(x4)
        #print(f"kb_window_larch: i1: {i1}, i2: {i2}, i3: {i3}, i4: {i4}")

        #5. Vectorized bounds checking
        i1, i2 = np.maximum(0, i1), np.maximum(0, i2)
        max_idx = seq_len - 1 # maximum valid index based on the sequence length
        i3, i4 = np.minimum(max_idx, i3), np.minimum(max_idx, i4) # ensure indices do not exceed the maximum valid index

        #6. Vectorized non-zero width checking
        i1 = np.where(i2 == i1, np.maximum(0, i2-1), i1) # if i2 is equal to i1, adjust i1 to ensure a non-zero width
        i3 = np.where(i4 == i3, np.maximum(i2, i4-1), i3) # if i4 is equal to i3, adjust i3 to ensure a non-zero width  

        # 7. Extract the acutal x values at these indices across the whol batch
        x1 = np.take_along_axis(x, i1, axis=1) # shape: (Batch, 1, 1)
        x2 = np.take_along_axis(x, i2, axis=1) # shape: (Batch, 1, 1)
        x3 = np.take_along_axis(x, i3, axis=1) # shape: (Batch, 1, 1)
        x4 = np.take_along_axis(x, i4, axis=1) # shape: (Batch, 1, 1)
        #print(f"kb_window_larch: x1 shape: {x1.shape}, x2 shape: {x2.shape}, x3 shape: {x3.shape}, x4 shape: {x4.shape}")
        
        # 8. Vecotorized final width adjustments
        x2 = np.where(x1 == x2, x2 + xeps, x2) # if x1 is equal to x2, adjust x2 to ensure a non-zero width
        x4 = np.where(x3 == x4, x4 + xeps, x4) # if x3 is equal to x4, adjust x3 to ensure a non-zero width
        #print(f"kb_window_larch: x2 adjusted shape: {x2.shape}, x3 adjusted shape: {x3.shape}")

        
        cen = (x4+x1) / 2.0
        wid = (x4-x1) / 2.0
        arg = 1 - (x-cen)**2 / (wid**2)
        #arg[np.where(arg<0)] = 0
        #arg = arg.at[arg < 0].set(0) # use JAX's array indexing to set negative values to zero
        arg = np.where(arg <0, 0.0, arg)
        scale = np.maximum(1.e-10, i0(dx)-1) # scale factor to normalize the window, using a small epsilon to avoid division by zero
        fwin = (i0(dx * np.sqrt(arg)) -1) /scale # calculate the window values using the Kaiser-Bessel function, normalized by the scale factor
        #print(f"kb_window_larch: fwin calculated with shape {fwin.shape}")    

        return fwin



    def loss_fn(self, model, batch_f):#, window_type = kb_window_larch):
        """
        Computes the loss function for the DeepONet.
        Args:
            model: The DeepONet model.
            inputs: Inputs to the model (u, y).
            outputs: True outputs (s).
        Returns:
            Loss value.
        """
        inputs_f, outputs_f = batch_f #Datagenrator 
        u_f, y_f, w_f = inputs_f #Datagenrator 
        s_f = outputs_f #Datagenrator 
        batched_model = jax.vmap(lambda u, y: model(u, y), in_axes=(0, 0))
        s_pred = batched_model(u_f, y_f)  # vmap the model to handle batches of data

        if self.loss_type == 'mse':
            t = (((w_f * s_f).flatten() - (w_f * s_pred).flatten()) ** 2) # * (weight * (y_f_max.flatten() - y_f.flatten())**2)
            #print(f"t shape: {t.shape}")
            loss_f = np.mean(t)
        

        elif self.loss_type == 'fft_mse':
            y_f_window = self.kb_window_larch(y_f, self.kmin, self.kmax, self.dk) # apply the window to the true EXAFS, this will help to reduce the noise in the FFT and focus on the region of interest in k-space. The parameters for the window can be adjusted to optimize the performance of the model.
            dk_overall = y_f[0,1,0] - y_f[0,0,0] # this is the spacing between the k values, which is used to calculate the frequency axis for the FFT
            freq = np.fft.rfftfreq(self.n_fft, d=dk_overall)
            r_axis = np.pi * freq # this is the r axis for the FFT, which is what we will use to apply the cutoff
            # ------ masks -------
            mask_roi = (r_axis >=1.0) & (r_axis <= 4.0) # this is the region of interest for the loss function, we want to focus on this region for the loss
            mask_expanded = mask_roi[None, :, None] # expand the mask to match the shape of the FFT output, add a singleton dimension for the FFT output

            # ----------- True EXAFS -----------
            s_f_new = y_f_window * s_f 
            larch_normalization = (1j * dk_overall) / np.sqrt(np.pi) # this is the normalization factor for the FFT to ensure that the amplitude of the FFT is consistent with the original signal, this is important for accurate comparison between the true and predicted EXAFS in the frequency domain. This normalization is derived from the properties of the Fourier transform and ensures that the energy in the time domain is preserved in the frequency domain.
            s_f_FFT_raw = np.fft.rfft(s_f_new, n=self.n_fft, axis=1) # FFT of the true EXAFS 
            s_f_FFT = np.conj(s_f_FFT_raw) * larch_normalization # apply the normalization to the FFT, and take the complex conjugate to match the convention used in EXAFS analysis, where the FFT is typically defined with a negative exponent in the Fourier transform. This ensures that the phase of the FFT is consistent with the original signal and allows for accurate comparison between the true and predicted EXAFS in the frequency domain.
            s_f_FFT_real = np.real(s_f_FFT)
            s_f_FFT_imag = np.imag(s_f_FFT)

            # ----------- Predicted EXAFS -----------
            s_pred_new = y_f_window * s_pred
            s_pred_FFT_raw = np.fft.rfft(s_pred_new, n=self.n_fft, axis=1) # FFT of the predicted EXAFS
            s_pred_FFT = np.conj(s_pred_FFT_raw) * larch_normalization # apply the normalization to the FFT, and take the complex conjugate to match the convention used in EXAFS analysis, where the FFT is typically defined with a negative exponent in the Fourier transform. This ensures that the phase of the FFT is consistent with the original signal and allows for accurate comparison between the true and predicted EXAFS in the frequency domain.
            s_pred_FFT_real = np.real(s_pred_FFT)
            s_pred_FFT_imag = np.imag(s_pred_FFT)

            # ----------- Loss Calculation (1.0 to 4.0 Angstroms) -----------
            #mse loss on the real and imaginary parts of the FFT
            diff_real = (s_f_FFT_real - s_pred_FFT_real) ** 2 # this is the MSE loss on the real part of the FFT, we want to minimize this
            diff_imag = (s_f_FFT_imag - s_pred_FFT_imag) ** 2

            masked_diff_real = diff_real * mask_expanded # apply the mask to focus on the region of interest in the FFT, this is where we want to minimize the loss
            masked_diff_imag = diff_imag * mask_expanded

            num_valid_points = np.sum(mask_expanded) # this is the number of valid points in the FFT that we are considering for the loss, used for normalization
            loss_real = np.sum(masked_diff_real) / num_valid_points # this is the MSE loss on the real part of the FFT, averaged over the valid points in the region of interest
            loss_imag = np.sum(masked_diff_imag) / num_valid_points

            # --------- Original EXAFS Loss Calculation -----------
            t = ((w_f * s_f).flatten() - (w_f * s_pred).flatten()) ** 2 # this is the MSE loss on the original EXAFS, we want to minimize this as well, it is important to include this in the loss function to ensure that the model is learning to predict the EXAFS accurately in the original domain, not just in the frequency domain. The FFT loss focuses on the overall shape and features of the EXAFS, while the MSE loss on the original EXAFS ensures that the model is also capturing the pointwise accuracy of the predictions.
            loss_f = loss_real + loss_imag + np.mean(t)
            
    

        return loss_f

    @nnx.jit
    def step(self, batch_f):
        """
        Performs a single training step.
        Args:
            batch_f: Batch of data (inputs, outputs).
        Returns:
            Loss value for the current step.
        """
        #loss, grads = nnx.value_and_grad(self.loss_fn)(self.optimizer.model, batch_f)  # compute the loss and gradients
        loss, grads = nnx.value_and_grad(self.loss_fn)(self.model, batch_f)  # compute the loss and gradients
        self.optimizer.update(grads)
        return loss
    
    @nnx.jit
    def eval_step_for_test(self, batch_f):
        """
        Performs a single evaluation step.
        Args:
            batch_f: Batch of data (inputs, outputs).
        Returns:
            Loss value for the current step.
        """
        #loss = self.loss_fn(self.optimizer.model, batch_f)  # compute the loss
        loss = self.loss_fn(self.model, batch_f)  # compute the loss
        return loss


    def to_numpy(self, batch):
        (u, y, w), s = batch
        return (onp.array(u), onp.array(y), onp.array(w)), onp.array(s)

    def train(self, 
              train_dataset, 
              test_dataset, 
              nIter = 10_000, 
              log_every=1000, 
              manager_best=None,
              manager_last = None,
              use_early_stopping=True,
              patience=50_000,
              min_delta_pct=0.01):
        """
        Trains the DeepONet model.
        Args:
            train_dataset: Training dataset.
            test_dataset: Testing dataset.
            nIter: Number of training iterations.
            log_every: Frequency of logging loss values.
            checkpoint_manager: Optional checkpoint manager for saving model checkpoints.
             patience: Number of iterations to wait for improvement before early stopping.
             min_delta_pct: Minimum percentage improvement in test loss to reset patience counter.
        """
        train_iter= iter(train_dataset) # create an iterator for the training dataset, this will allow us to loop through the dataset and get batches of data for training
        test_iter = iter(test_dataset)
        
        #--- early stopping parameters ---
        best_test_loss = float('inf')
        iterations_without_improvement = 0
        # --- early stopping criteria ---

        pbar = trange(nIter, desc="Training DeepONet")
        for it in pbar:
            try:
                train_batch= next(train_iter) # get the next batch from the training dataset
                train_batch = self.to_numpy(train_batch) # convert to numpy arrays before going to jax.device_put

            except StopIteration: # if the train dataset iterator is exhausted, reinitialize it
                train_iter = iter(train_dataset)
                train_batch = next(train_iter) # get the next batch from the training dataset
                train_batch = self.to_numpy(train_batch) # convert to numpy arrays before going to jax.device_put


            # the GPU transfer
            # move the entire batch (nested tuple) to GPU
            train_batch = jax.device_put(train_batch)

            train_loss = self.step(train_batch) # perform a training step
            
            # ensure we evaluate on the very last step
            is_last_step = (it == nIter - 1)

            if it % log_every == 0 or is_last_step: # log the training and testing loss every log_every iterations, and also on the last iteration
                try:
                    test_batch = next(test_iter) # get the next batch from the testing dataset
                    test_batch = self.to_numpy(test_batch) # convert to numpy arrays before going to jax.device_put
                except StopIteration: # if the test dataset iterator is exhausted, reinitialize it
                    test_iter = iter(test_dataset)
                    test_batch = next(test_iter) # get the next batch from the testing dataset
                    test_batch = self.to_numpy(test_batch) # convert to numpy arrays before going to jax.device_put

                # move the entire batch (nested tuple) to GPU
                test_batch = jax.device_put(test_batch)
                
                # evaluate on test set
                test_loss = self.eval_step_for_test(test_batch) # perform a testing step
                self.loss_training_log.append(float(train_loss))
                self.loss_testing_log.append(float(test_loss))

                # ------ Early stopping check
                if test_loss < best_test_loss * (1.0 - min_delta_pct):
                    best_test_loss = test_loss
                    iterations_without_improvement = 0 # reset patience counter
                else:
                    iterations_without_improvement += log_every
                # ------------

                # Progress bar update
                pbar.set_postfix({
                    'Train Loss': f"{train_loss:.4e}",
                    'Test Loss': f"{test_loss:.4e}",
                    'Patience': f"{iterations_without_improvement}/{patience}"
                })


                #if checkpoint_manager is not None: # save the model checkpoint every log_every iterations
                if manager_best is not None or manager_last is not None: # save the model checkpoint every log_every iterations
                    _, state = nnx.split(self.model)
                    pure_dict_state = nnx.to_pure_dict(jax.device_get(state)) 
                    save_args = ocp.args.Composite(
                                               state=ocp.args.StandardSave(pure_dict_state))#,)
                    
                    #1. save to the best manager 
                    if manager_best is not None:
                        manager_best.save(step=it,
                                        args=save_args,
                                        metrics={'test_loss': float(test_loss)}
                                        ) 

                    #2. save to the last manager
                    if manager_last is not None:
                        manager_last.save(step=it,
                                        args=save_args
                                        )


                # Trigger early stopping if patience is exceeded
                #if iterations_without_improvement >= patience:
                if use_early_stopping and iterations_without_improvement >= patience:
                    print(f"\nEarly stopping triggered at iteration {it}!")
                    print(f"Test loss did not improve by more than {min_delta_pct*100}% for {patience} iterations.")
                    pbar.close()
                    break

        #if checkpoint_manager is not None: # wait until all checkpoints are saved before exiting the training loop
        #    checkpoint_manager.wait_until_finished()
        if manager_best is not None:
            manager_best.wait_until_finished()
        if manager_last is not None:
            manager_last.wait_until_finished()

    def predict(self, U_star, Y_star):
        """
        Makes predictions using the trained DeepONet model.
        Args:
            U_star: Input data for the branch network.
            Y_star: Input data for the trunk network.
        Returns:
            Predictions of the DeepONet model.
        """
        # vmap the model to compute predictions
        batched_model = jax.vmap(lambda u, y: self.model(u, y), in_axes=(0, 0))
        predictions = batched_model(U_star, Y_star)
        return predictions

