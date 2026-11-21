import os
import numpy as onp
import jax.numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.model_selection import train_test_split
import json


def evaluate_and_plot(model, 
                      U_input,
                      True_X_x, 
                      X_input, 
                      S_true, 
                      indices, 
                      names, 
                      elements, 
                      k_grid, 
                      X_lim_min,
                        X_lim_max,
                      save_path=None, 
                      title_suffix=""):
    """
    Handles prediction, FFT calculation, and PDF generation for a given set of data.
    
    Parameters:
    - model: The trained DeepONet model for k-space prediction.
    - U_input: Branch input (XANES) for the samples to evaluate.
    - True_X_x: The original energy grid for the XANES data, used for plotting the input.
    - X_input: Trunk input (k-grid) for the samples to evaluate.
    - S_true: The true χ(k) values for the samples, used for comparison.
    - indices: The indices of the samples being evaluated, used for matching with True_X_x.
    - names: The names of the samples, used for plot titles.
    - elements: The elements corresponding to the samples, used for plot titles.
    - k_grid: The original k-grid used for the model, needed for FFT calculations.
    - X_lim_min, X_lim_max: The limits for the energy grid to plot the input XANES.
    - save_path: The file path to save the generated PDF of plots.
    - title_suffix: An optional suffix to add to plot titles for clarity.

    """
    # 1. Run Prediction
    S_pred = model.predict(U_input, X_input)
    print(f"Prediction complete. Shape: {S_pred.shape}")

    # 2. Precompute Windows
    all_windows = model.kb_window_larch(x=X_input, 
                                        xmin=model.kmin, 
                                        xmax=model.kmax, 
                                        dx=model.dk)
    dk_overall = k_grid[0, 1] - k_grid[0, 0]
    larch_norm = (1j * dk_overall) / np.sqrt(np.pi)

    S_pred_FFT = np.conj(np.fft.rfft(S_pred * all_windows, n=model.n_fft, axis=1)) * larch_norm
    S_true_FFT = np.conj(np.fft.rfft(S_true * all_windows, n=model.n_fft, axis=1)) * larch_norm

    # I want these to be cut off at 6 Å, so I will compute the r_axis and then apply a mask to only keep the values up to 6 Å for plotting and comparison.
    
    r_axis_full = np.fft.rfftfreq(model.n_fft, d=dk_overall) * np.pi

    R_mag_pred_full = np.abs(S_pred_FFT)
    R_mag_true_full = np.abs(S_true_FFT)
    mask_full = r_axis_full <= 6.0

    r_axis_return = r_axis_full[mask_full]
    R_mag_pred = R_mag_pred_full[:, mask_full]
    R_mag_true = R_mag_true_full[:, mask_full]

    
    if save_path is not None:
        with PdfPages(save_path) as pdf:
            for i in range(S_pred.shape[0]):
                fig, (ax0, ax1, ax2, ax3) = plt.subplots(4, 1, figsize=(8, 16))
                
                # --- Plot 0: U_input (Branch Input / XANES) ---
                # Squeeze U_input because it's likely (N, 1, features)
                u_to_plot = np.squeeze(U_input[i])
                # Assuming E_grid is (N, features), we use indices[i] to get the matching energy row
                current_E = True_X_x[indices[i], X_lim_min:X_lim_max]
                
                ax0.plot(current_E, u_to_plot, color='black', linewidth=1.5, label='Input XANES')
                ax0.set_title(f'ID: {names[i]} ({elements[i]}) {title_suffix}', fontsize=12, fontweight='bold')
                ax0.set_ylabel('Normalized $\mu(E)$')
                ax0.legend(); ax0.grid(True, alpha=0.3)   

                # --- Plot 1: k-space ---
                # Use the provided indices to index into the original k_grid
                current_k = k_grid[indices[i], :]
                ax1.plot(current_k, S_pred[i, :, 0], label='Predicted', color='blue', linestyle='--')
                ax1.plot(current_k, S_true[i, :, 0], label='True', color='orange')
                ax1.set_title(f'Sample {elements[i]} - {names[i]} {title_suffix}')
                ax1.set_xlabel('k (1/Angstrom)')
                ax1.set_ylabel('χ(k)')
                ax1.legend(); ax1.grid(True)

                # --- FFT Calculation ---
                window = all_windows[i].flatten()
                s_pred_window = S_pred[i, :, 0] * window
                s_test_window = S_true[i, :, 0] * window

                s_pred_FFT = np.conj(np.fft.rfft(s_pred_window, n=model.n_fft)) * larch_norm
                s_test_FFT = np.conj(np.fft.rfft(s_test_window, n=model.n_fft)) * larch_norm

                freq = np.fft.rfftfreq(model.n_fft, d=dk_overall)
                r_axis = np.pi * freq
                mask = r_axis <= 6.0
                
                # --- Plot 2: R-space (Full) ---
                ax2.plot(r_axis[mask], np.real(s_pred_FFT)[mask], 'b--', label='Pred Real')
                ax2.plot(r_axis[mask], np.imag(s_pred_FFT)[mask], 'b:', label='Pred Imag')
                ax2.plot(r_axis[mask], np.abs(s_pred_FFT)[mask], 'purple', linestyle='--', label='Pred Mag')
                ax2.plot(r_axis[mask], np.abs(s_test_FFT)[mask], 'green', label='True Mag')
                ax2.set_title('FFT Components'); ax2.set_xlabel('R (Angstrom)')
                ax2.legend(loc='upper right', fontsize='small', ncol=2); ax2.grid(True)

                # --- Plot 3: R-space (Zoomed) ---
                mask_roi = (r_axis >= 1.0) & (r_axis <= 4.0)
                ax3.plot(r_axis[mask_roi], np.real(s_pred_FFT)[mask_roi], 'b--', label='Pred Real')
                ax3.plot(r_axis[mask_roi], np.real(s_test_FFT)[mask_roi], 'orange', label='True Real')
                ax3.plot(r_axis[mask_roi], np.imag(s_pred_FFT)[mask_roi], 'purple', linestyle=':', label='Pred Imag')
                ax3.plot(r_axis[mask_roi], np.imag(s_test_FFT)[mask_roi], 'green', label='True Imag')
                ax3.set_title('Zoomed FFT (1-4 Å)'); ax3.set_xlabel('R (Angstrom)')
                ax3.legend(loc='upper right', fontsize='small', ncol=2); ax3.grid(True)

                plt.tight_layout()
                pdf.savefig()
                plt.close()
                
        print(f"Saved plots to {save_path}")
    else:
        print("No save path provided, skipping PDF generation.")
    
    return S_pred, R_mag_pred, R_mag_true, r_axis_return # Return predictions for .mat saving


def train_test_single_element(Element_list, Data_name_list, XAFS, ele, test_size=0.1, random_state=42):
    """
    Train/test split for training on a SINGLE element only.
    All samples of `ele` are split into train and test sets.
    No other elements are included. `Infer_range` is always None
    (there is no held-out inference element when training on a single element).

    For Zn, the split mirrors train_test_element: the four hardcoded samples
    in ``zn_keep_test`` are always reserved as the test set, and every other
    Zn sample goes to training (``test_size`` / ``random_state`` are ignored).

    For all other elements a random ``test_size`` fraction is held out.

    Parameters
    ----------
    Element_list  : list/array of element symbols for every sample in the dataset.
    Data_name_list: list/array of sample names.
    XAFS          : list/array of XAFS spectra – used only to determine total
                    dataset length for building the global index array.
    ele           : str  – the element to train on, e.g. 'Zn', 'Fe', 'Cu', 'Mn'.
    test_size     : float – fraction of the element's samples to hold out for
                    testing when ele != 'Zn' (default 0.10 → 90 / 10 split).
    random_state  : int  – random seed for reproducibility (default 42).

    Returns
    -------
    Train_range : numpy int array of indices into the full dataset for training.
    Test_range  : numpy int array of indices into the full dataset for testing.
    Infer_range : None  (no separate inference split for single-element mode).
    """
    print('--- Running train_test_single_element ---')
    print(f'Total dataset length (XAFS): {len(XAFS)}')

    all_indices    = onp.arange(len(XAFS))
    Element_list   = onp.array(Element_list)
    Data_name_list = onp.array([str(d).strip() for d in Data_name_list])

    # 1. Isolate indices that belong to the requested element
    mask_ele    = (Element_list == ele)
    ele_indices = all_indices[mask_ele]
    ele_names   = Data_name_list[mask_ele]

    if len(ele_indices) == 0:
        raise ValueError(
            f"No samples found for element '{ele}'. "
            f"Available elements: {onp.unique(Element_list).tolist()}"
        )

    print(f"Element '{ele}': {len(ele_indices)} samples found.")

    # 2. Split strategy depends on the element
    if ele == 'Zn':
        # Mirror the manual Zn split used in train_test_element:
        # the four canonical test samples are always held out.
        zn_keep_test = ['XAS_0337', 'XAS_0902', 'XAS_0904', 'XAS_0905']
        train_idx, test_idx = [], []
        for idx, name in zip(ele_indices, ele_names):
            if name in zn_keep_test:
                test_idx.append(idx)
            else:
                train_idx.append(idx)

        missing = [n for n in zn_keep_test if n not in ele_names]
        if missing:
            print(f"  Warning: the following zn_keep_test samples were not found "
                  f"in the dataset and will be skipped: {missing}")

        if len(test_idx) == 0 and len(ele_indices) >= 2:
            print("  Warning: none of zn_keep_test found; falling back to 90/10 split.")
            Train_range, Test_range = train_test_split(
                ele_indices,
                test_size=test_size,
                random_state=random_state,
                shuffle=True
            )
            Train_range = onp.array(Train_range, dtype=int)
            Test_range  = onp.array(Test_range,  dtype=int)
        else:
            Train_range = onp.array(train_idx, dtype=int)
            Test_range  = onp.array(test_idx,  dtype=int)
    else:
        # Generic random split for all other elements
        if len(ele_indices) < 2:
            raise ValueError(
                f"Only {len(ele_indices)} sample(s) found for '{ele}' – "
                "need at least 2 to form a train/test split."
            )
        Train_range, Test_range = train_test_split(
            ele_indices,
            test_size=test_size,
            random_state=random_state,
            shuffle=True
        )
        Train_range = onp.array(Train_range, dtype=int)
        Test_range  = onp.array(Test_range,  dtype=int)

    Infer_range = None   # no held-out inference set in single-element mode

    print(
        f"Split complete → Train: {len(Train_range)}, "
        f"Test: {len(Test_range)}, Infer: 0"
    )
    return Train_range, Test_range, Infer_range


def train_test_element(Element_list, Data_name_list, XAFS, ele=None, num_ele=None, num_zn_in_train=0, save_dir=None):
    
    """
    Generates train, test, and inference indices for XAFS datasets, featuring 
    stratified splitting, custom routing for Zinc (Zn), and ablation study support.

    Base Behavior:
    - Performs a standard 90/10 stratified split on all elements except Zn.
    - Zn uses a hardcoded test set of 4 specific samples ('XAS_0337', 'XAS_0902', 
      'XAS_0904', 'XAS_0905') with the rest routed to training. 

    Ablation & Removal (The `ele` and `num_ele` parameters):
    - Normal Split (ele=None, num_ele=None): Standard split, no elements removed.
    - Full Removal (ele='Cu', num_ele=None): The specified element is completely 
      removed from both train and test sets and placed entirely into Infer_range.
    - Ablation (ele='Cu', num_ele=25): Keeps exactly `num_ele` samples in the 
      training set. The remaining training samples are moved to the infer_range.

    Parameters
    ----------
    Element_list : list or array
        Element symbols corresponding to each sample (e.g., ['Zn', 'Cu', 'Mn']).
    Data_name_list : list or array
        Sample identifiers corresponding to each sample (e.g., ['XAS_0902', 'XAS_0905']).
    XAFS : list or array
        XAFS spectra, used primarily to determine the total number of samples.
    ele : str, optional
        The target element for removal or ablation (e.g., 'Cu' or 'Zn'). Default is None.
    num_ele : int, optional
        The exact number of `ele` samples to keep in the training set during an 
        ablation study. If None while `ele` is specified, full removal is triggered.
    num_zn_in_train : int, default=0
        If > 0, overrides the hardcoded Zn test set. Randomly plucks this exact 
        number of Zn samples to keep in training, routing the rest to testing.
    save_dir : str, optional
        Directory path to save the resulting test set sample names as a JSON file.

    Returns
    -------
    Train_range : numpy.ndarray
        Indices for the training samples.
    Test_range : numpy.ndarray
        Indices for the testing samples.
    Infer_range : numpy.ndarray or None
        Indices for inference samples (only populated if full removal is triggered).
    """
    print('--- Running train_test_element ---')
    print(f'Test to see what length XAFS: {len(XAFS)}')
    all_indices = onp.arange(len(XAFS))
    Element_list = onp.array(Element_list)
    Data_name_list = onp.array([str(d).strip() for d in Data_name_list])
    
    # # 1. Handle "Reserved for Inference" (The element we remove entirely from training)
    # if ele is not None:
    #     print(f"Element reserved for inference: {ele}")
    #     mask_infer = (Element_list == ele)
    #     Infer_range = all_indices[mask_infer]
    #     # These indices are now "gone" from the pool used for Train/Test
    #     pool_indices = all_indices[~mask_infer]
    # else:
    #     print("No element reserved for inference.")
    #     Infer_range = None
    #     pool_indices = all_indices

    # 2. Within the remaining pool, handle Zn specifically vs others
    zn_keep_test = ['XAS_0337', 'XAS_0902', 'XAS_0904', 'XAS_0905']

    # Identify what's left in our pool
    pool_indices = all_indices # do split FRIST so we keep the same test sample in test set.
    pool_elements = Element_list[pool_indices]
    pool_names = Data_name_list[pool_indices]
    
    # Mask for Zn within the current pool
    mask_zn_in_pool = (pool_elements == 'Zn')
    
    # --- Logic for Non-Zn samples (Stratified Split) ---
    non_zn_indices = pool_indices[~mask_zn_in_pool]
    non_zn_elements = pool_elements[~mask_zn_in_pool]
    
    if len(non_zn_indices) > 0:
        train_idx_other, test_idx_other = train_test_split(
            non_zn_indices,
            test_size=0.1,
            random_state=42,
            stratify=non_zn_elements
        )
    else:
        train_idx_other, test_idx_other = onp.array([]), onp.array([])

    # --- Logic for Zn samples (Manual Split) ---
    zn_indices_in_pool = pool_indices[mask_zn_in_pool]
    zn_names_in_pool = pool_names[mask_zn_in_pool]
    
    train_idx_zn = []
    test_idx_zn = []
    
    # for idx, name in zip(zn_indices_in_pool, zn_names_in_pool):
    #     if name in zn_keep_test:
    #         test_idx_zn.append(idx)
    #     else:
    #         train_idx_zn.append(idx)
            
    # If num_zn_to_remove > 0, randomly pluck that many Zn samples from train_idx_zn and add to test_idx_zn
    if num_zn_in_train > 0:
        # ========== making a random test set from training pool ===========
        print(f"Ignoring hadrcoded test list. Randomly plucking {num_zn_in_train} Zn samples to train/test.")
        rng = onp.random.default_rng(seed=42)  # Use a random generator for reproducibility
        shuffled_zn = list(zn_indices_in_pool.copy())  # Shuffle the list to ensure randomness,
        rng.shuffle(shuffled_zn)  # Shuffle the list to ensure randomness alwasy gives the same reproducible order

        n_keep = min(num_zn_in_train, len(shuffled_zn))  # Ensure we don't try to remove more Zn samples than we have in the training pool
        train_idx_zn = shuffled_zn[:n_keep]
        test_idx_zn = shuffled_zn[n_keep:]
        # save the names of the Zn and indices samples that were randomly plucked for testing
        print(f"Randomly plucked Zn samples for testing: {[str(Data_name_list[i]) for i in test_idx_zn]}")
    
    else:
        for idx, name in zip(zn_indices_in_pool, zn_names_in_pool):
            if name in zn_keep_test:
                test_idx_zn.append(idx)
            else:
                train_idx_zn.append(idx)
        if len(test_idx_zn) == 0 and len(zn_indices_in_pool) >= 2:
            print("Warning: none of zn_keep_test found; falling back to 90/10 split for Zn.")
            train_idx_zn, test_idx_zn = train_test_split(
                zn_indices_in_pool,
                test_size=0.1,
                random_state=42,
                shuffle=True
            )
        
        
    # now handle ablation AFTER stable split.
    infer_range = []
    if ele is not None:
        # find the specific element inside the freshly genrated training pool.
        ele_in_train_mask = (Element_list[train_idx_other] == ele)
        ele_train_indices = train_idx_other[ele_in_train_mask]


        if num_ele is not None:
            # Ablation MODEL Keep exadtly 'num_ele' in training.
            print(f'Ablation: Keeping {num_ele} samples of {ele} in training, moving the rest to test set.')
            rng = onp.random.default_rng(seed=42)  # Use a random generator for
            shuffled_ele = ele_train_indices.copy()  # Shuffle the list to ensure randomness
            rng.shuffle(shuffled_ele)  # Shuffle the list to ensure randomness

            keep_for_train = shuffled_ele[:num_ele]

            non_ele_train_indices = train_idx_other[~ele_in_train_mask]
            train_idx_other = onp.concatenate([non_ele_train_indices, keep_for_train])
            # Move the rest of the ele samples to test set
            move_to_infer = shuffled_ele[num_ele:]
            infer_range = move_to_infer
            print(f"Moved {len(move_to_infer)} samples of {ele} from training to inference.")

        else:
            # Full rmeoval mode: Move all samples of the specified element to inference
            print(f"Element reserved for inference: {ele}")
            ele_in_test_mask = (Element_list[test_idx_other] == ele)  # Find the element in the test set
            ele_test_indices = test_idx_other[ele_in_test_mask]       # Move these to inference
            infer_range = onp.concatenate([ele_train_indices, ele_test_indices])  # Combine
            # Remove these indices from train and test sets
            train_idx_other = train_idx_other[~ele_in_train_mask]
            test_idx_other = test_idx_other[~ele_in_test_mask]
    else:
        print("No element reserved for inference.")


        # =========== adding to test set from training pool ===========
        # print(f"Randomly plucking {num_zn_in_train} Zn samples from training pool to add to test set.")
        # rng=onp.random.default_rng(seed=42)  # Use a random generator for reproducibility
        # shuffled_train_zn = train_idx_zn.copy() # Shuffle the list to ensure randomness
        # rng.shuffle(shuffled_train_zn) # Shuffle the list to ensure randomness
        
        # n_keep = min(num_zn_in_train, len(shuffled_train_zn)) # Ensure we don't try to remove more Zn samples than we have in the training pool

        # train_idx_zn = shuffled_train_zn[:n_keep]
        # extra_test_zn = shuffled_train_zn[n_keep:]

        # test_idx_zn.extend(extra_test_zn) # Add the extra Zn samples to the test set    
        # =========== adding to test set from training pool ===========
    # 3. Combine and Shuffle, if zn idx is empty, it will just concatenate the non-zn indices
    Train_range = onp.concatenate([train_idx_other, train_idx_zn]).astype(int)
    Test_range = onp.concatenate([test_idx_other, test_idx_zn]).astype(int)
    
    if len(infer_range) > 0:
        Infer_range = onp.array(infer_range, dtype=int) # Convert to numpy array for consistency
    else:
        Infer_range = onp.array([], dtype=int)  # Empty array if no inference samples

    onp.random.seed(42) # For reproducibility
    onp.random.shuffle(Train_range)

    # ==================== SAVE TEST SET FOR INFERENCE ====================
    filename = f"test_set_{ele}_{num_ele}.json" if ele is not None else "test_set.json"
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        filepath = os.path.join(str(save_dir), filename)
    else:
        filepath = filename

    # Save the actual test names to a JSON file so you can double check the 11 Cu stay the same
    try:
        test_names_to_save = Data_name_list[Test_range].tolist()
        with open(filepath, 'w') as f:
            json.dump(test_names_to_save, f, indent=4)
        print(f"Test set securely saved to: {filepath}")
    except Exception as e:
        print(f"Could not save test set: {e}")
    # ====================================================================

    print(f"Train size: {len(Train_range)}, Test size: {len(Test_range)}, Infer size: {len(Infer_range) if Infer_range is not None else 0}")
    
    return Train_range, Test_range, Infer_range



def train_val_test_element(Element_list, Data_name_list, XAFS, ele=None, num_zn_in_train=0, save_dir=None):
    """
    Returns indices for an 80/10/10 train/val/test split based on element type. 
    If an element is provided in `ele`, it reserves all samples of that element for inference only. 
    
    For Zn samples:
    - 4 specific samples are reserved for validation.
    - 4 specific samples are reserved for testing.
    - The remaining Zn goes into training.
    
    Parameters:
    Element_list: list/array of element symbols
    Data_name_list: list/array of sample names
    XAFS: list/array of XAFS spectra
    ele : str -> Element to completely hold out for inference (e.g., 'Zn', 'Cu', or 'Mn')
    num_zn_in_train: int -> Number of Zn samples to keep in the training pool. Excess 
                            Zn will be dumped into the test set.
                            
    Returns:
    Train_range, Val_range, Test_range, Infer_range
    """
    print('--- Running train_val_test_element ---')
    print(f'Length of XAFS: {len(XAFS)}')
    
    all_indices = onp.arange(len(XAFS))
    Element_list = onp.array(Element_list)
    Data_name_list = onp.array([str(d).strip() for d in Data_name_list])

    # 1. Handle "Reserved for Inference"
    if ele is not None:
        print(f"Element reserved for inference: {ele}")
        mask_infer = (Element_list == ele)
        Infer_range = all_indices[mask_infer]
        # These indices are now "gone" from the pool used for Train/Validation/Test
        pool_indices = all_indices[~mask_infer]
    else:
        print("No element reserved for inference.")
        Infer_range = None
        pool_indices = all_indices

    # 2. Handle Zn vs Others
    zn_keep_val = ['XAS_0336', 'XAS_0338', 'XAS_0339', 'XAS_0341']
    zn_keep_test = ['XAS_0337', 'XAS_0902', 'XAS_0904', 'XAS_0905']
    
    pool_elements = Element_list[pool_indices]
    pool_names = Data_name_list[pool_indices]
    mask_zn_in_pool = (pool_elements == 'Zn')

    # --- Logic for Non-Zn samples (Stratified 80/10/10 Split) ---
    non_zn_indices = pool_indices[~mask_zn_in_pool]
    non_zn_elements = pool_elements[~mask_zn_in_pool]

    if len(non_zn_indices) > 0:
        # Split 1: 80% Train, 20% Temp (Val + Test)
        train_idx_other, temp_idx_other, _, temp_elements = train_test_split(
            non_zn_indices, 
            non_zn_elements,
            test_size=0.2, 
            random_state=42, 
            stratify=non_zn_elements
        )
        
        # Split 2: 50% Val, 50% Test (from the 20% Temp -> 10% / 10% overall)
        val_idx_other, test_idx_other = train_test_split(
            temp_idx_other,
            test_size=0.5,
            random_state=42,
            stratify=temp_elements
        )
    else:
        train_idx_other, val_idx_other, test_idx_other = onp.array([]), onp.array([]), onp.array([])

    # --- Logic for Zn samples (Manual Split) ---
    zn_indices_in_pool = pool_indices[mask_zn_in_pool]
    zn_names_in_pool = pool_names[mask_zn_in_pool]

    train_idx_zn = []
    val_idx_zn = []
    test_idx_zn = []

    for idx, name in zip(zn_indices_in_pool, zn_names_in_pool): # Iterate over Zn samples in the pool
        if name in zn_keep_val:
            val_idx_zn.append(idx)
        elif name in zn_keep_test:
            test_idx_zn.append(idx)
        else:
            train_idx_zn.append(idx)

    # Randomly pluck excess Zn from train and dump to test based on num_zn_in_train
    if num_zn_in_train > 0:
        print(f"Keeping {num_zn_in_train} Zn samples in training pool, moving rest to test set.")
        rng = onp.random.default_rng(seed=42)  
        shuffled_train_zn = train_idx_zn.copy() 
        rng.shuffle(shuffled_train_zn) 

        n_keep = min(num_zn_in_train, len(shuffled_train_zn)) 

        train_idx_zn = shuffled_train_zn[:n_keep]
        extra_test_zn = shuffled_train_zn[n_keep:]

        test_idx_zn.extend(extra_test_zn)    

    # 3. Combine and Shuffle
    Train_range = onp.concatenate([train_idx_other, train_idx_zn]).astype(int)
    Val_range = onp.concatenate([val_idx_other, val_idx_zn]).astype(int)
    Test_range = onp.concatenate([test_idx_other, test_idx_zn]).astype(int)

    onp.random.seed(42) 
    onp.random.shuffle(Train_range)
    onp.random.shuffle(Val_range)
    onp.random.shuffle(Test_range)

    # ==================== SAVE VAL/TEST SETS FOR INFERENCE ====================
    _fname = f"val_test_set_zn_{num_zn_in_train}.json"
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        filename = os.path.join(str(save_dir), _fname)
    else:
        filename = _fname

    split_export = {
        "num_zn_in_train": num_zn_in_train,
        # Zn-only val/test samples
        "zn_val_indices":  [int(i) for i in val_idx_zn],
        "zn_val_names":    [str(Data_name_list[i]) for i in val_idx_zn],
        "zn_test_indices": [int(i) for i in test_idx_zn],
        "zn_test_names":   [str(Data_name_list[i]) for i in test_idx_zn],
        # Full combined sets (Non-Zn + Zn)
        "full_val_indices":  [int(i) for i in Val_range],
        "full_val_names":    [str(Data_name_list[i]) for i in Val_range],
        "full_test_indices": [int(i) for i in Test_range],
        "full_test_names":   [str(Data_name_list[i]) for i in Test_range],
    }

    with open(filename, 'w') as f:
        json.dump(split_export, f, indent=4)

    print(f"Saved val/test sets (val: {len(Val_range)}, test: {len(Test_range)}) to '{filename}'")
    # ==========================================================================

    print(f"Train size: {len(Train_range)} | Val size: {len(Val_range)} | Test size: {len(Test_range)} | Infer size: {len(Infer_range) if Infer_range is not None else 0}")

    return Train_range, Val_range, Test_range, Infer_range