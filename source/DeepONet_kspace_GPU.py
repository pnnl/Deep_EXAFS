# ==============================================================================
# DEEPONET CONFIGURATION SETTINGS
# See source/README.md for full descriptions and defaults.
# ==============================================================================
#
# --- Environment Variables (optional; defaults shown) ---
# TRAIN_ON        = "XAFS"               # "XAFS" or "MUE"
# TRAIN_ITER      = "kspace_Train_10_25" # selects x_lim_max via k_lim_mapping / x_lim_mapping
# X_LIM_MIN       = 0                    # start index of branch input slice
# INFER_ELE       = "None"               # "Mn", "Zn", "Cu", or "None"
# NUM_ELE         = "None"               # integer count to keep in training for ablation, or "None"
# NUM_ZN_IN_TRAIN = 0                    # >0 overrides canonical 4-sample Zn test set
# TRAIN_ELE       = "None"               # single-element mode (e.g. "Fe", "Zn") or "None"
# OUTPUT_BASE     = "<repo>/outputs"     # base output directory
# INFERENCE_DIR   = "inference_11"       # top-level run folder under OUTPUT_BASE
# NETWORK_SIZE    = "network_sizes_0"    # subfolder under INFERENCE_DIR
# JAX_SEED        = 0                    # PRNG seed
# EPOCHS          = 150_001              # number of training iterations
#
# --- Hardcoded in Script ---
# loss_t          = "fft_mse"            # "fft_mse" or "mse"
# patience_window = 50_001
# stop_early      = False
# Nnetwork        = 200
# ==============================================================================

import os
from functools import partial
import sys
from pathlib import Path
import optax
import pathlib
import scipy.io
import numpy as onp
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import json
import jax
import jax.numpy as np
from jax import random, grad, vmap, jit, device_put, device_get
from jax.example_libraries import optimizers
from jax.nn import selu
from jax.nn import tanh
from jax.flatten_util import ravel_pytree
from torch.utils import data
from tqdm import trange
import pandas as pd
from flax import nnx
import orbax.checkpoint as ocp
from plotting_eval import evaluate_and_plot, train_test_element, train_test_single_element, train_val_test_element

# === Import modules with aliases ===
from deeponet_GPU import DataGenerator as DeepONet_DataGen, DeepONet 

# ==============================================================================
# BASE DIRECTORIES
# ==============================================================================
SCRIPT_DIR = Path(__file__).resolve().parent          # Deep_EXAFS/source
REPO_ROOT = SCRIPT_DIR.parent                        # Deep_EXAFS
OUTPUT_BASE = Path(os.environ.get("OUTPUT_BASE", REPO_ROOT / "outputs"))

#_____________________
# Folder to save
#_____________________

train_on = os.environ.get('TRAIN_ON', 'XAFS').upper() # default to XAFS if not set
Train_iter = os.environ.get('TRAIN_ITER', 'kspace_Train_10_25') # default to XAFS kspace_Train_10_25

print(f"Training iteration: {Train_iter}, Training Mode: {train_on}")


# Dictionary mapping the Train_iter to the specific x_lim_max calculation
x_lim_mapping = {
    'kspace_Train_550': 400,
    'kspace_Train_400': 399 - 99,  
    'kspace_Train_300': 399 - 166, 
    'kspace_Train_200': 399 - 232,
    'kspace_Train_100': 399 - 299
}

k_lim_mapping = {
    'kspace_Train_12': 400,
    'kspace_Train_10_25': 338,
    'kspace_Train_8_87': 290,
    'kspace_Train_7_25': 234,
    'kspace_Train_5_12': 160
    }

jax_seed = int(os.environ.get('JAX_SEED', 0)) # default to 0 if not set
print(f"JAX seed: {jax_seed}")
test_folder = os.environ.get('NETWORK_SIZE', 'network_sizes_0') # default to 'network_sizes_1' if not set
stop_early = False #True or 'False' for whether to use early stopping based on test loss. 
inference_dir = os.environ.get('INFERENCE_DIR', 'inference_11') # default to 'inference_11' if not set
# Build save_dir relative to OUTPUT_BASE (set OUTPUT_BASE env var to override on HPC)
save_dir = OUTPUT_BASE / inference_dir / test_folder / Train_iter / f"run_key_{jax_seed}"


if train_on == 'XAFS': #'CHIK':
    x_lim_max = k_lim_mapping.get(Train_iter, 338)
else:
    x_lim_max = x_lim_mapping.get(Train_iter, (399 -99)) # default to 400 eV (399- 47 insted of 400 if Train_iter not in mapping
x_lim_min = int(os.environ.get('X_LIM_MIN', 0)) #(399-332))) # if default to 50 eV put (399 - 332), 0 is for using the full range.
loss_t= 'fft_mse' # or 'mse' 
epochs = int(os.environ.get('EPOCHS', 150_001))
patience_window = 50_001
act = selu

infer_env = os.environ.get('INFER_ELE', 'None') # default to 'None' if not set, But, 'None', , 'Mn', 'Zn', 'Cu' for inference on those elements. Set to 'None' to not keep any element out for inference and just do a regular train/test split.
infer_ele = None if infer_env.lower() == 'none' else infer_env # set to None if 'none' is passed in, otherwise use the specified element
num_ele = os.environ.get('NUM_ELE', 'None') # default to 'None' if not set, which means all elements will be used for training and testing. If set to an integer, it will randomly select that many elements to keep in the training set, and the rest will be kept out for inference only. This allows for ablation studies on the number of elements used for training.
num_ele = None if num_ele.lower() == 'none' else int(num_ele) # set to None if 'none' is passed in, otherwise use the specified integer
num_zn_in_train = int(os.environ.get('NUM_ZN_IN_TRAIN', 0)) # default to 0 if not set, which means all Zn samples will be in the test set (on top of the 4 core test samples) when Zn is not reserved for inference only. This allows to train on different amounts of Zn, from 0 to all Zn samples.

# TRAIN_ELE: when set to an element symbol (e.g. 'Fe', 'Zn'), the script trains
# exclusively on that element using train_test_single_element(). Set to 'None'
# (or leave unset) to use the normal multi-element train_test_element() pathway.
train_ele_env = os.environ.get('TRAIN_ELE', 'None')
train_ele = None if train_ele_env.lower() == 'none' else train_ele_env
print(f"Configured with x_lim_max index: {x_lim_max}, x_lim_min index: {x_lim_min}, loss type: {loss_t}, epochs: {epochs}, inference element: {infer_ele}, num_zn_in_train: {num_zn_in_train}")


# create the directory if it does not exist
save_dir.mkdir(parents=True, exist_ok=True)
print(f"Save directory: {save_dir}")

#_____________________
# Load .mat file
#_____________________
if __name__ == "__main__":
    mat_file = str(REPO_ROOT / "data" / "processed" / "DeepKAN_mat_file.mat")

    data_mat = scipy.io.loadmat(mat_file, simplify_cells=True)
    print(f"Data loaded from {mat_file}")
    print(f'keys for data_mat: {data_mat.keys()}')

    ID, Data_name, Element, E0, Full_X_x, Full_X_y, XAFS, kspace, XAFS_interp, k_interp, Full_XAFS_x, Full_XAFS_y = ( #), Full_Chik_k_x, Full_Chik_k_y = (
        data_mat["ID"],
        data_mat["Name"],
        data_mat["Element"],
        data_mat["E0"].astype(np.float64),
        data_mat["Full_Xanes_eV"].astype(np.float64),
        data_mat["Full_Xanes_u"].astype(np.float64),
        data_mat["XAFS"],
        data_mat["k"],
        data_mat["XAFS_interp"],
        data_mat["k_interp"],
        data_mat['Full_XAFS_interp_k'].astype(np.float64),
        data_mat['Full_XAFS_interp_u'].astype(np.float64)
    )

    print(f"Full_X_x shape: {Full_X_x.shape}, Full_X_y shape: {Full_X_y.shape}")
    print(f'Full_Chi_x shape: {Full_XAFS_x.shape}, Full_Chi_y shape: {Full_XAFS_y.shape}')
    
    # what is the index for the values of in Full_Chi_x that are 5.12, 7.25, 8.87, 10.25, and 12?
    k_list = [5.12, 7.25, 8.87, 10.25, 12]
    print(f"Finding indices for k values: {k_list}")

    k_list_indx = {}
    for k_val in k_list:
        k_index = onp.argmin(onp.abs(Full_XAFS_x[:,0] - k_val))
        k_list_indx[k_val] = k_index
        print(f"Index for k={k_val}: {k_index}, Full_XAFS_x at this index: {Full_XAFS_x[k_index,0]}")


    # ----------------------------------------

    if train_ele is not None:
        # ---- Single-element mode: train and test on one element only ----
        print(f"Single-element training mode: '{train_ele}'")
        Train_range, Test_range, Infer_range = train_test_single_element(
            Element,
            Data_name,
            XAFS,
            ele=train_ele
        )
    else:
        # ---- Multi-element mode (original behaviour) ----
        Train_range, Test_range, Infer_range = train_test_element(
            Element,
            Data_name,
            XAFS,
            ele=infer_ele, #if infer_ele is not None, all the elements will be kept out of the training, validaiton, and test sets, and will be used for inference only. If infer_ele is None, then all elements will be used for training and testing.
            num_ele = num_ele, # number of elements to keep  the training, used for ablation study.
            num_zn_in_train=num_zn_in_train,
            save_dir=save_dir
        )

    Ntrain = len(Train_range)
    Ntest = len(Test_range)
    print(f"Total Combined Split: {Ntrain} training samples, {Ntest} test samples,\n total {Ntrain + Ntest} samples")
    if infer_ele is not None:
        print(f"Number of {infer_ele}: {len(Infer_range)} samples for inference (kept out of training and test sets)")
    

    unique_elements_train, counts_train = onp.unique(Element[Train_range], return_counts=True)
    unique_elements_test, counts_test = onp.unique(Element[Test_range], return_counts=True)
    print("Training set element distribution:")
    for elem, count in zip(unique_elements_train, counts_train):
        print(f"{elem}: {count} samples")
    print("-" * 35)
    print(f"Total Training Samples: {sum(counts_train)}")
    print("\nTest set element distribution:")
    for elem, count in zip(unique_elements_test, counts_test):  
        print(f"{elem}: {count} samples")
        if elem == 'Zn':
            #print the Zn test_IDs
            zn_test_indices = [i for i in Test_range if Element[i] == 'Zn']
            zn_test_IDs = Data_name[zn_test_indices]
            print(f"Zn test samples: {len(zn_test_IDs)}")
            print(f"Zn test sample IDs: {zn_test_IDs}")
    print("-" * 35)
    print(f"Total Test Samples: {sum(counts_test)}")
    print("-" * 35)
    
    ### ---- create inputs for trained DeepONet model for all inference samples:
    # Identify all inference indices across the entire dataset
    if infer_ele is not None:
        all_indices = np.arange(len(XAFS))
        all_infer_indices = Infer_range #all_indices[mask_all_inference]
        name_list_all_infer = Data_name[all_infer_indices]
        print(f"Total {infer_ele} samples for inference: {len(all_infer_indices)}")

    # _____________________
    # DeepONet model parameters
    # _____________________
    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)
    if not os.path.isfile(save_dir / 'input.txt'):
        X_lim_max = x_lim_max #400 #(399-343) #eV index, 400 is entire range
        print(f"X_lim_max set to {X_lim_max}")
        X_lim_min = x_lim_min
        print(f"X_lim_min set to {X_lim_min}")

        with open(save_dir / "input.txt", 'w', encoding='utf-8') as f:
            f.write("%d \n" % X_lim_min)
            f.write("%d \n" % X_lim_max)
        
        print(f"Successfully wrote X_lim_min and X_lim_max to {save_dir}/input.txt")
    else:
        with open(save_dir/ 'input.txt') as f:
            lines = f.readlines()
        X_lim_max = int(lines[1].strip())
        X_lim_min = int(lines[0].strip())

    X_lim = X_lim_max - X_lim_min
    print(f"X_lim from input.txt: {X_lim}")

    Nnetwork = 200
    layers_branch = [X_lim,Nnetwork,Nnetwork,Nnetwork,Nnetwork,Nnetwork] 
    layers_trunk  = [1, Nnetwork, Nnetwork,Nnetwork,Nnetwork,Nnetwork] 
    print(f"layers_branch layers: {len(layers_branch)}")
    print(f"layers_trunk layers: {len(layers_trunk)}")
    # _____________________
    # Preprocess data for DeepONet
    # _____________________

    # Transpose data arrays to have shape (num_samples, num_features)
    True_X_x = np.transpose(Full_X_x)  # Full Xanes_eV unstandardized (x_axis)
    True_X_y = np.transpose(Full_X_y) # Full Xanes_u  (y_axis)
    print(f'True_X_x shape (Full Xanes_eV): {True_X_x.shape}')
    print(f'True_X_y shape (Full Xanes_u): {True_X_y.shape}')
    
    # ========================== place XAFS HERE ==========================
    True_XAFS_x = np.transpose(Full_XAFS_x)
    True_XAFS_y = np.transpose(Full_XAFS_y)
    print(f'True_XAFS_x shape (Full XAFS_k): {True_XAFS_x.shape}')
    print(f'True_XAFS_y shape (Full XAFS_u): {True_XAFS_y.shape}')
    # ========================== place XAFS HERE ==========================    

    k_interp = np.array(k_interp)
    XAFS_interp = np.array(XAFS_interp)
    print(f'k_interp shape: {k_interp.shape}')
    print(f'XAFS_interp shape: {XAFS_interp.shape}')

    print(f'train_on: {train_on}')

    if train_on == 'XAFS': 
        U_source = True_XAFS_y # branch input for training
        X_source = True_XAFS_x # for prediction/ground truth comparison
        print("Using XAFS data for training.")
        # normalize the XAFS data to have zero mean and unit variance
        plt.figure(figsize=(10, 6))
        for i in range(5):
            plt.plot(X_source[i,:], U_source[i,:], label=f'Sample {i}')
        plt.title("Examples XAFS Data (Unnormalized)")
        plt.xlabel("k (1/Å)")
        plt.ylabel("XAFS (u)")
        plt.grid()
        plt.savefig(save_dir / 'examples_xafs_unnormalized.png')
        plt.close()

        ###### -------- min max normalization (fit on TRAIN ONLY) --------
        # IMPORTANT: compute chi_min/chi_max from the TRAINING rows only
        # (Train_range) so no information from the test/inference sets leaks
        # into the normalization. The fitted constants are then applied to the
        # ENTIRE U_source, so when Test_range / Infer_range are sliced out
        # below they are automatically normalized with the TRAIN statistics.
        if not os.path.isfile(save_dir / 'chi_min_max.txt'):
            chi_min = float(onp.min(U_source[Train_range]))
            chi_max = float(onp.max(U_source[Train_range]))
            with open(save_dir / "chi_min_max.txt", 'w', encoding='utf-8') as f:
                f.write("%f \n" % chi_min)
                f.write("%f \n" % chi_max)
            print(f"Successfully wrote TRAIN-only chi_min and chi_max to {save_dir}/chi_min_max.txt: {chi_min}, {chi_max}")
            # check
            print(f'Test range min: {onp.min(U_source[Test_range])}, max: {onp.max(U_source[Test_range])}')
        else:
            with open(save_dir / 'chi_min_max.txt') as f:
                lines = f.readlines()
            chi_min = float(lines[0].strip())
            chi_max = float(lines[1].strip())
            print(f"Read chi_min and chi_max from {save_dir}/chi_min_max.txt: {chi_min}, {chi_max}")

        # Apply the TRAIN-fitted transform to the whole array. Test and
        # inference slices (U_source[Test_range], U_source[Infer_range]) created
        # later inherit this exact scaling automatically.
        U_source = (U_source - chi_min) / (chi_max - chi_min)

        # ---- cross-check: where does the TEST set land after train-fit scaling? ----
        # If the test set has values more extreme than train, these will fall
        # slightly outside [0, 1] (expected, not an error).
        test_norm_min = float(onp.min(U_source[Test_range]))
        test_norm_max = float(onp.max(U_source[Test_range]))
        print(f"Normalized TRAIN range: [0.0, 1.0] (by construction, chi_min={chi_min:.4f}, chi_max={chi_max:.4f})")
        print(f"Normalized TEST  range: [{test_norm_min:.4f}, {test_norm_max:.4f}] "
              f"(outside [0,1] => test has more extreme values than train)")
        ###### -------- min max normalization (fit on TRAIN ONLY) --------

    else:
        U_source = True_X_y # branch input for training
        X_source = True_X_x # for prediction/ground truth comparison
        print("Using MUE data for training.")
    

    print(f"U_source shape: {U_source.shape}, X_source shape: {X_source.shape}")
    print(f"dtype of U_source: {U_source.dtype}, dtype of X_source: {X_source.dtype}")

    Data_names = onp.array([str(name).strip() for name in Data_name])
    
    ele_list_train = Element[Train_range]
    ele_list_test = Element[Test_range]
    name_list_train = Data_names[Train_range]
    name_list_test = Data_names[Test_range] 
    print(f"ele_list_train size: {ele_list_train.size}, should be {Ntrain}")
    print(f"ele_list_testsize: {ele_list_test.size}, should be {Ntest}")
  

    # inference samples
    if infer_ele is not None:
        ele_list_infer = Element[Infer_range]
        name_list_infer = Data_names[Infer_range]
        print(f"ele_list_infer size: {ele_list_infer.size}, should be {len(Infer_range)}")
        print(f"name_list_infer size: {name_list_infer.size}, should be {len(Infer_range)}")



    Train_element = pd.DataFrame(ele_list_train)
    Train_element.to_csv(save_dir / 'train_element_list.txt', index=False, header=['Element'], sep='\t')

    Test_element = pd.DataFrame(ele_list_test)
    Test_element.to_csv(save_dir / 'test_element_list.txt', index=False, header=['Element'], sep='\t')
    if infer_ele is not None:
        Infer_element = pd.DataFrame(ele_list_infer)
        Infer_element.to_csv(save_dir / 'infer_element_list.txt', index=False, header=['Element'], sep='\t')

    print("Train_range size: ", Train_range.size, "should be ", Ntrain)
    print("Test_range size: ", Test_range.size, "should be ", Ntest)
    if infer_ele is not None:
        print("Infer_range size: ", Infer_range.size, "should be ", len(Infer_range))

    train_df = pd.DataFrame(Train_range)
    train_df.to_csv(save_dir / 'train_ranges.txt', index=False, header=True, sep='\t')


    Test_df = pd.DataFrame(Test_range)
    Test_df.to_csv(save_dir / 'test_ranges.txt', index=False, header=True, sep='\t')

    if infer_ele is not None:
        Infer_df = pd.DataFrame(Infer_range)
        Infer_df.to_csv(save_dir / 'infer_ranges.txt', index=False, header=True, sep='\t')

    #### ------ for full train -----####
    U_train_don = U_source[Train_range, X_lim_min:X_lim_max]
    X_train_don = k_interp[Train_range, :] # predict at what we have is true
    S_train_don = XAFS_interp[Train_range, :]
    w_train_don = np.ones_like(S_train_don)

    # test data
    U_test_don = U_source[Test_range, X_lim_min:X_lim_max]
    X_test_don  = k_interp[Test_range, :]
    S_test_don = XAFS_interp[Test_range, :]
    w_test_don = np.ones_like(S_test_don)

    ### ---- prepare inference data -------
    # Prepare the Branch input (U_input) for all Zn
    if infer_ele is not None:
        U_all_infer = U_source[Infer_range, X_lim_min:X_lim_max]
        k_all_infer = k_interp[Infer_range, :] 
        S_true_all_infer = XAFS_interp[Infer_range, :]





    #### ----- reshape data for DeepONet ----- ####
    shift = 0 if train_on == 'XAFS' else 1 # shift to -1 for MUE, no shift for XAFS
    U_train_don = np.reshape(U_train_don,(-1,1,U_train_don.shape[1]))-shift # shift to -1 for mue, none for chik
    X_train_don = np.reshape(X_train_don,(-1,X_train_don.shape[1],1)) 
    S_train_don = np.reshape(S_train_don,(-1,S_train_don.shape[1],1))
    w_train_don = np.reshape(w_train_don,(-1,w_train_don.shape[1],1)) # each weight multiplies to each row for the loss function


    U_test_don = np.reshape(U_test_don,(-1,1,U_test_don.shape[1]))-shift # shift to -1 for meu, none for chik
    X_test_don = np.reshape(X_test_don,(-1,X_test_don.shape[1],1))
    S_test_don = np.reshape(S_test_don,(-1,S_test_don.shape[1],1))
    w_test_don = np.reshape(w_test_don,(-1,w_test_don.shape[1],1))

    ### ---reshape inference data --- ###
    if infer_ele is not None:
        U_all_infer = np.reshape(U_all_infer,(-1,1,U_all_infer.shape[1]))-shift # shift to -1 for meu, none for chik
        k_all_infer = np.reshape(k_all_infer,(-1,k_all_infer.shape[1],1))
        S_true_all_infer_reshaped = np.reshape(S_true_all_infer, (-1, S_true_all_infer.shape[1], 1))

    print(f'k_interp shape: {k_interp.shape}, S_test_don shape: {S_test_don.shape}')
    print(f'U_train_don shape: {U_train_don.shape}, X_train_don shape: {X_train_don.shape}, S_train_don shape: {S_train_don.shape}, w_train_don shape: {w_train_don.shape}')
    
    


    # Data generators for DeepONet
    train_dataset_don = DeepONet_DataGen(U_train_don, X_train_don, S_train_don, w_train_don)
    test_dataset_don = DeepONet_DataGen(U_test_don, X_test_don, S_test_don, w_test_don)

    train_dataloader = data.DataLoader(train_dataset_don, batch_size=10, shuffle=True, 
                                       num_workers = 0,#num_cpus, # 0
                                       pin_memory = False) # pin memory for faster transfer to GPU

    test_dataloader = data.DataLoader(test_dataset_don, batch_size=Test_range.size, shuffle=False,
                                      num_workers = 0,#num_cpus,
                                      pin_memory=False)#True, # pin memory for faster transfer to GPU

    print("\n ... Training DeepONet model for k-space EXAFS prediction ... \n")
   
    

    key = random.PRNGKey(jax_seed)  # Random key for initialization, set by SLURM environment variable or default to 0

   

    final_model = DeepONet(key, layers_branch , layers_trunk,
                           loss_type=loss_t,
                           activation=act,
                           n_fft = 2**11,
                           k_cutoff=12.0,
                           kmin=2.0,
                           kmax=10.5,
                           dk=3.0)
    


    #### ----- Checkpointing setup ----- ####
    options_best = ocp.CheckpointManagerOptions(max_to_keep=1,
                                           best_fn=lambda x: x['test_loss'], # save the best model based on test loss
                                           best_mode='min'
                                             )
    
    options_last = ocp.CheckpointManagerOptions(max_to_keep=1)

    ckpt_path= (save_dir / 'checkpoint')
    mngr_best = ocp.CheckpointManager(ckpt_path / 'best',
                                 options=options_best)
    
    mngr_last = ocp.CheckpointManager(ckpt_path / 'last',
                                      options=options_last)
    ### ----- Checkpointing setup done ----- ####

    ### ----- Training ----- ####
    final_model.train(
        train_dataloader, 
        test_dataloader, 
        nIter = epochs, 
        log_every=1000, 
        manager_best=mngr_best,
        manager_last=mngr_last,
        use_early_stopping=stop_early,
        patience=patience_window) 
    
    print('\n ... Training done ...')

    scipy.io.savemat(save_dir / 'DeepONet_kspace_EXAFS_training_log.mat', {
        'loss_training_log': onp.array(final_model.loss_training_log),
        'loss_testing_log': onp.array(final_model.loss_testing_log)
    })
    print(f"Saved DeepONet training log to {save_dir / 'DeepONet_kspace_EXAFS_training_log.mat'}")

    # plot training loss and validation loss (loss_testing_log holds the
    # validation-set loss because val_dataloader is passed as the 2nd arg to train)
    plt.figure(figsize=(10, 6))
    plt.plot(final_model.loss_training_log, label='Training Loss', color='blue')
    plt.plot(final_model.loss_testing_log, label='Test Loss', color='orange')
    plt.title('DeepONet Training and Testing Loss')
    plt.xlabel('Iteration (x1000)')
    plt.ylabel('Loss')
    plt.yscale('log')
    plt.legend()
    plt.grid()
    plt.savefig(save_dir / f'{Train_iter}_DeepONet_kspace_EXAFS_Loss.pdf')
    print(f"Saved DeepONet training and testing loss plot to {save_dir}")
    plt.close()




    #### ------- restore the last model and predict with it ------ ####
    abs_model_last = DeepONet(key, layers_branch , layers_trunk,
                         loss_type=loss_t,
                         activation=act,
                         n_fft = 2**11,
                         k_cutoff=12.0,
                         kmin=2.0,
                         kmax=10.5,
                         dk=3.0)
    
    graphdef_last, abstract_state_last = nnx.split(abs_model_last)
    last_step = mngr_last.latest_step()
    print(f'Restoring last step model from epoch {last_step}')
    
    raw_data_dict_last = mngr_last.restore(last_step)['state']
    wrapped_data_last = {'model': raw_data_dict_last}
    nnx.replace_by_pure_dict(abstract_state_last, wrapped_data_last)
    restored_model_last = nnx.merge(graphdef_last, abstract_state_last)
    print('Last model restored from checkpoint.')

    #### ------- restore the best model and predict with it ------ ####    
    abs_model_best = DeepONet(key, layers_branch , layers_trunk,
                         loss_type=loss_t,
                         activation=act,
                         n_fft = 2**11,
                         k_cutoff=12.0,
                         kmin=2.0,
                         kmax=10.5,
                         dk=3.0)
    
    graphdef, abstract_state = nnx.split(abs_model_best)
    best_step = mngr_best.best_step()
    if best_step is not None:
        metrics=mngr_best.metrics(best_step)
        best_loss=metrics['test_loss'] # although this is called test_loss, 
        print(f'Restoring best model from epoch {best_step} with validation loss {best_loss:.6e}')
    
    raw_data_dict_best = mngr_best.restore(best_step)['state']
    wrapped_data_best = {'model': raw_data_dict_best}
    nnx.replace_by_pure_dict(abstract_state, wrapped_data_best)
    restored_model_best = nnx.merge(graphdef, abstract_state)
    print('Best model restored from checkpoint.')

    #### ------- predict with the restored models and save results ------ ####
    # predict test with the last model
    S_pred_last, R_mag_pred_last, R_mag_true_last, R_axis_last = evaluate_and_plot(restored_model_last, 
        U_test_don, 
        X_source,
        X_test_don, 
        S_test_don, 
        Test_range, 
        Data_names[Test_range], 
        Element[Test_range], 
        k_interp,  
        X_lim_min, X_lim_max, 
        save_dir / f"last_{Train_iter}_test_kspace_predictions.pdf",
        title_suffix="(Last Model)"
    )


    
    # predict test with the best model
    S_pred_best, R_mag_pred_best, R_mag_true_best, R_axis_best = evaluate_and_plot(restored_model_best, 
        U_test_don, 
        X_source,
        X_test_don, 
        S_test_don, 
        Test_range, 
        Data_names[Test_range], 
        Element[Test_range], 
        k_interp, 
        X_lim_min, 
        X_lim_max, 
        save_dir / f"best_{Train_iter}_test_kspace_predictions.pdf", 
        title_suffix="(Best Model)"
    )


    if infer_ele is not None:
        print(f"\n ... Predicting k-space EXAFS for all {infer_ele} samples with the best model ... \n")
        # predict and inference for all inference with the best model
        S_all_infer_pred, R_mag_infer_pred, R_mag_infer_true, R_axis_infer = evaluate_and_plot(restored_model_best, 
            U_all_infer, 
            X_source,
            k_all_infer, 
            S_true_all_infer_reshaped, 
            all_infer_indices, 
            Data_names[all_infer_indices], 
            Element[all_infer_indices], 
            k_interp, 
            X_lim_min, X_lim_max, 
            save_dir / f"best_{Train_iter}_all_inference.pdf", 
            title_suffix=f"(Full {infer_ele} Set)"
        )


    mat_results = {'XANES_eV_test':X_source[Test_range,:], #X_x.T[Test_range, :], # before had X_x[0, :], put all X_x, no, X_x[Test_range, :]
                                'XANES_y_test':U_test_don,
                                'kspace_pred_last_test':S_pred_last,
                                'kspace_pred_best_test':S_pred_best,
                                'kspace_test':S_test_don,
                                'kspace_x_test': X_test_don,
                                'R_space_pred_best_test':R_mag_pred_best,
                                'R_space_true_test': R_mag_true_best,
                                'R_axis_test': R_axis_best,
                                'R_space_pred_last_test':R_mag_pred_last,
                                'R_space_true_last_test': R_mag_true_last,
                                'R_axis_last_test': R_axis_last,
                                'Test_IDs': name_list_test,
                                'Test_elements': ele_list_test,
                                'Test_ranges': Test_range,
                                'Best_step': best_step,
                                'Best_test_loss': best_loss,
                                'Train_IDs': name_list_train,
                                'Train_elements': ele_list_train,
                                'Train_ranges': Train_range
    }
    # append eleemnt inference arrays if applicable:
    if infer_ele is not None:
        mat_results.update({
            'XANES_eV_all_infer': X_source[all_infer_indices,X_lim_min:X_lim_max], # just for printing
            'XANES_y_all_infer': U_all_infer,
            'Infer_IDs_all': name_list_all_infer,
            'k_space_pred_infer': S_all_infer_pred,
            'k_space_true_infer': S_true_all_infer_reshaped,
            'k_space_axis_infer': k_interp[all_infer_indices, :],
            'R_space_pred_infer': R_mag_infer_pred,
            'R_space_true_infer': R_mag_infer_true,
            'R_axis_infer': R_axis_infer
        })
    
    fname = save_dir / f"{Train_iter}_kspace_predictions.mat"
    scipy.io.savemat(fname, mat_results)
    print(f"Saved k-space prediction results to {fname}")

