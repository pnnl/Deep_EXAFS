import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import jax.numpy as jnp
import pickle as pkl
import numpy.polynomial.polynomial as npp
from scipy.optimize import curve_fit
from collections import Counter

class DataProcessor:
    def __init__(self, filepath, plots_dir=None):
        self.filepath = filepath
        if plots_dir is None:
            repo_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
            plots_dir = os.path.join(repo_root, 'outputs', 'preprocessing', 'prepare_TrainingData')
        self.plots_dir = plots_dir
        os.makedirs(self.plots_dir, exist_ok=True)
        # open the pkl file
        with open(filepath, 'rb') as f:
            self.data = pkl.load(f)
        print(f"Keys in loaded data: {self.data.keys()}")
        print(f"Number of items in first entry pointed by key 0: {len(self.data[0])}")
        print(f"List the keys for the first entry pointed by key 0: {self.data[0].keys()}")
        print(f"size of 'data_full' dataframe for first entry: {self.data[0]['data_full'].shape}")
        print(f"columne names for 'data_full' dataframe for first entry: {self.data[0]['data_full'].columns}")
        print(f"size of 'data_main' dataframe for first entry: {self.data[0]['data_main'].shape}")
        print(f"columne names for 'data_main' dataframe for first entry: {self.data[0]['data_main'].columns}")
        print(f"size of 'data_kxafs' dataframe for first entry: {self.data[0]['data_kxafs'].shape}")
        print(f"columne names for 'data_kxafs' dataframe for first entry: {self.data[0]['data_kxafs'].columns}")


        
    def shift_norm(self):#, energy_shift = 800):
        """
        (Revised: was E0 +30eV. Changed to E0 only.)
        Subtract E0 from eV, cut off data below E0 of -50 eV
        and k=12 calculation for eV. Call this a new dataframe 'data_cutoff' in
        the data dictionary with columns:
        'eV', 'SPLINE', 'Normalized_xmu', 'E0'
        But E0 is the new_E0 found earlier.
        Brought XAFS from the 'data_full' dataframe to this new dataframe for reference, 
        and used this cutoff along with k to intefpolate later.  
        
        """
        for entry in self.data: # loop through each entry in the data dictionary
            df = self.data[entry]['data_main'] # get the dataframe for the current entry
            df2 = self.data[entry]['data_full']
            if entry <10: 
                print(f"Processing entry {entry} with key_name {self.data[entry]['key_name']}")
            energy = df['eV'].to_numpy() # get the energy values as a numpy array
            #spline = df['SPLINE'].to_numpy()
            #norm_xmu = df['Normalized_xmu'].to_numpy()
            norm_xmu = df['NORMAL'].to_numpy()
            XAFS = df2['XAFS'].to_numpy()
            k = df2['K'].to_numpy()
            

            E0 = self.data[entry]['E0']
            print(f"Entry {entry} key_name: {self.data[entry]['key_name']}, E0: {E0}")


            # subtract E0
            n=400 # number of points to keep after cutoff
            energy_shifted = energy - E0

            positive_ks = k[k > 0]
            if len(positive_ks) > 0:
                 first_pos_k = positive_ks[0]
                 if first_pos_k >= 0.5:
                     print(f"WARNING [{self.data[entry]['key_name']}]: First positive k is {first_pos_k:.3f}, which is >= 0.5!")
            # We need k_new to be interpolated to conduct FFT later.
            k_fine_grid = jnp.linspace(0.5, 12, n) # interpolate k to have the same length as energy

            # this is what is saved.
            XAFS_fine_grid = jnp.interp(k_fine_grid, k, XAFS) # interpolate XAFS to the fine k grid for later use.
            Chi_k = XAFS_fine_grid / (k_fine_grid**3) # divide by k^3 to get chi(k) for later in training
            Chi_k_k = XAFS_fine_grid / (k_fine_grid**2) # divide by k^2 to get chi(k) for later in training
            Chi_k_k2 = XAFS_fine_grid / (k_fine_grid) # divide by k^1 to get chi(k) for later in training
            # now cut off data below E0 of -50 eV, so we will only keep data from -50 eV to the end.
            

            # get cutoff info for the shifted E0.
            # find where -50 eV is in the shifted energy grid, and cut off data below that
            # to energy_shift_cutoff.
            energy_shift = (12**2 * 3.81 + E0) # k~12 conversion to eV, this is the new cutoff energy based on the shifted E0.
            energy_shift_cutoff = energy_shift - E0 # this is the cutoff energy in the shifted energy grid, which should be around 50 eV.
            eV_fine_grid = jnp.linspace(-50, energy_shift_cutoff, n) # new energy grid from -50 eV to the new cutoff energy based on shifted E0.
            XANES_fine_grid = jnp.interp(eV_fine_grid, energy_shifted, norm_xmu) # interpolate XANES to the new energy grid based on shifted E0.
            
 
            data_1 = pd.DataFrame({
                'eV': eV_fine_grid,
                'NORMAL': XANES_fine_grid
            })

            interp_k_df = pd.DataFrame({
                'K': k_fine_grid,
                'XAFS': XAFS_fine_grid,
                'Chi_k': Chi_k,
                'Chi_k_k': Chi_k_k,
                'Chi_k_k2': Chi_k_k2
            })

            
            # add to data dictionary
            #self.data[entry]['data_shift_norm'] = data_1
            self.data[entry]['data_norm_interp'] = data_1
            self.data[entry]['data_XAFS_interp'] = interp_k_df
            
            # plot only the first 5 entries
            if entry < 10: 
                print(f"energy_shift_cutoff for {self.data[entry]['key_name']}: {energy_shift_cutoff} eV")
                plt.figure(figsize=(8,4))
                plt.plot(eV_fine_grid, XANES_fine_grid, lw=1.2, label='Normalized xmu (shifted), interpolated grid')
                plt.axvline(0, color = 'gray', ls='--', lw=0.8, label=f'E0 position, {E0} eV')
                plt.xlabel('Energy (eV) shifte by E0')
                plt.ylabel('Intensity')
                plt.title(f'Shifted spectrum for {self.data[entry]["key_name"]}')
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(self.plots_dir, f'shifted_xanes_{self.data[entry]["key_name"]}.png'))
                plt.close()


            if entry < 10:
                plt.figure(figsize=(8,4))
                plt.plot(k, XAFS, lw=1.2, label='Original XAFS data')
                plt.plot(k_fine_grid, XAFS_fine_grid, lw=1.2, label='Shifted and interpolated XAFS data')
                plt.axvline(0.5, color='gray', ls='--', lw=0.8, label='k=0.5 A^-1')
                plt.axvline(12, color='black', ls='--', lw=0.8, label='k=12 A^-1')
                plt.xlabel(f'k (A$^{-1}$) calculated by E0: {E0} eV')
                plt.ylabel('XAFS Intensity')
                plt.title(f'Original vs Shifted XAFS for {self.data[entry]["key_name"]}')
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(self.plots_dir, f'xafs_orig_vs_interp_{self.data[entry]["key_name"]}.png'))
                plt.close()

            if entry < 10:
                plt.figure(figsize=(8,4))
                plt.plot(k_fine_grid, Chi_k, lw=1.2, label='Chi(k) = XAFS/k^3 (shifted and interpolated)')
                plt.axvline(0.5, color='gray', ls='--', lw=0.8, label='k=0.5 A^-1')
                plt.axvline(12, color='black', ls='--', lw=0.8, label='k=12 A^-1')
                plt.xlabel(f'k (A$^{-1}$) calculated by E0: {E0} eV')
                plt.ylabel('Chi(k) Intensity')
                plt.title(f'Chi(k) for {self.data[entry]["key_name"]}')
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(self.plots_dir, f'chik_{self.data[entry]["key_name"]}.png'))
                plt.close()

            if entry < 10:
                plt.figure(figsize=(8,4))
                plt.plot(k_fine_grid, Chi_k_k, lw=1.2, label='Chi(k)*k = XAFS/k^2 (shifted and interpolated)')
                plt.axvline(0.5, color='gray', ls='--', lw=0.8, label='k=0.5 A^-1')
                plt.axvline(12, color='black', ls='--', lw=0.8, label='k=12 A^-1')
                plt.xlabel(f'k (A$^{-1}$) calculated by E0: {E0} eV')
                plt.ylabel('Chi(k)*k Intensity')
                plt.title(f'Chi(k)*k for {self.data[entry]["key_name"]}')
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(self.plots_dir, f'chik_k_{self.data[entry]["key_name"]}.png'))
                plt.close()

            if entry < 10:
                plt.figure(figsize=(8,4))
                plt.plot(k_fine_grid, Chi_k_k2, lw=1.2, label='Chi(k)*k^2 = XAFS/k (shifted and interpolated)')
                plt.axvline(0.5, color='gray', ls='--', lw=0.8, label='k=0.5 A^-1')
                plt.axvline(12, color='black', ls='--', lw=0.8, label='k=12 A^-1')
                plt.xlabel(f'k (A$^{-1}$) calculated by E0: {E0} eV')
                plt.ylabel('Chi(k)*k^2 Intensity')
                plt.title(f'Chi(k)*k^2 for {self.data[entry]["key_name"]}')
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(self.plots_dir, f'chik_k2_{self.data[entry]["key_name"]}.png'))
                plt.close()

            if entry == 0:    
                print(f"Name is first entry is {self.data[entry]['key_name']}")
                print(f"Example of 'data_norm_interp' dataframe for entry 0:\n {self.data[entry]['data_norm_interp'].head()} and shape: {self.data[0]['data_norm_interp'].shape}")  
                
                print(f"Example of the new_k values for entry 0, showing k values around 0.5 and 12 A^-1: \n{self.data[0]['data_XAFS_interp'].iloc[20:50]}")
                #print(f"Example of 'data_XAFS_interp' dataframe for entry 0:\n {k_new_orginal_df.to_string()}")
                #print(f"k_XAFS_df for entry 0, showing k values around 0.5 and 12 A^-1 and their corresponding XAFS values: \n{k_XAFS_df}")
        
            if entry == 7:
                print(f"Name is first entry is {self.data[entry]['key_name']}")
                print(f"Example of 'data_norm_interp' dataframe for entry 7:\n {self.data[entry]['data_norm_interp'].head()} and shape: {self.data[0]['data_norm_interp'].shape}")  

    
    def normalize_post_shift(self):
        """
        Divides the target column of each spectrum by the average
        of its own values between index 200 and 500 index. This is a normalization method that scales the spectrum 
        based on its own values in a specific energy range. The normalized values are stored in a new column 'NORMAL' 
        in the dataframe for each spectrum. This method is used to ensure that the spectra are on a comparable scale 
        for further analysis and processing.
        """

        for entry in self.data:
            df = self.data[entry]['data_norm_interp'] # shifted and interpolated data
            vals = df['NORMAL'].to_numpy()
            energy = df['eV'].to_numpy()
            #y_spline= df['SPLINE'].to_numpy()

            tail_average = np.mean(vals[200:500]) # average of values between index 200 and 400
            normalized_vals = vals / tail_average
            #normalized_spline = y_spline /  tail_average

            self.data[entry]['data_norm_interp']['NORMAL_Normed'] = normalized_vals
            #self.data[entry]['data_norm_interp']["SPLINE_Normed"] = normalized_spline

            if entry < 5:
                plt.figure(figsize=(8,4))
                plt.plot(energy, vals, lw=1.2, label='Original NORMAL values')
                plt.plot(energy, normalized_vals, lw=1.2, label='Normalized NORMAL values')
                #plt.plot(energy, normalized_spline, lw=1.2, label='Normalized SPLINE values')
                plt.axvline(0, color = 'gray', ls='--', lw=0.8, label='E0 eV position')
                plt.xlabel('Energy (eV) relative to E0')
                plt.ylabel('Intensity')
                plt.title(f'Post-shift Normalization for {self.data[entry]["key_name"]}')
                plt.legend()
                # show horizaontline y=1
                plt.axhline(1, color='red', ls='--', lw=0.8, label='y=1 reference line')
                plt.tight_layout()
                plt.savefig(os.path.join(self.plots_dir, f'post_shift_norm_{self.data[entry]["key_name"]}.png'))
                plt.close()


    def XAFS(self):
        """
        Uses 'data_kxafs' to create a new dataframe 'data_XAFS' in the data dictionary
        # Make new k column corresponding to the 
        # new E0 shifted to zero. 
        """
        for entry in self.data:
            df = self.data[entry]['data_kxafs']
            k = df['K'].to_numpy()
            xafs = df['XAFS'].to_numpy()

            data_XAFS = pd.DataFrame({
                'k': k,# this is original k, not the new k after shift, because we will use the original k for interpolation and feeding into KAN model
                'XAFS': xafs
            })
            self.data[entry]['data_XAFS'] = data_XAFS

            if entry < 5:
                print(f'Entry: {entry}, key_name: {self.data[entry]["key_name"]}')
                plt.figure(figsize=(8,4))
                plt.plot(k, xafs, lw=1.2, label='XAFS data')
                plt.xlabel('k (1/Angstrom)')
                plt.ylabel('XAFS Intensity')
                plt.title(f'XAFS spectrum for {self.data[entry]["key_name"]}')
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(self.plots_dir, f'xafs_{self.data[entry]["key_name"]}.png'))
                plt.close()

            if entry < 5:
                print(f'Entry: {entry}, key_name: {self.data[entry]["key_name"]}')
                plt.figure(figsize=(8,4))
                plt.plot(k, xafs, lw=1.2, label='XAFS data, k_new from shifted energy')
                plt.xlabel('k (1/Angstrom)')
                plt.ylabel('XAFS Intensity')
                plt.title(f'XAFS spectrum for {self.data[entry]["key_name"]}')
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(self.plots_dir, f'xafs_k_shifted_{self.data[entry]["key_name"]}.png'))
                plt.close()


    def data_summary(self):
        """ Take self.data[entry]['data_KAN'] and make a .mat file with 
        the following arrays:
        xval_out: energy values (eV) for all entries
        yval_out: SPLINE values for all entries
        nxval: number of energy values (eV) for all entries
        intyval: NORMAL values for all entries
        """

        full_XANES_y_list = []
        full_XANES_x_list = []
        key_name = []
        key_list = []
        element_list = []
        E0_list = []
        xafs_list = []
        k_list = []
        xafs_interp = []
        k_interp = []
        chik_interp = []
        chik_k_interp = []
        chik_k2_interp = []


        for entry in self.data:
            key_name.append(self.data[entry]['key_name'])
            key_list.append(entry)
            element_list.append(self.data[entry]['Element'])
            E0_list.append(self.data[entry]['E0'])


        for entry in self.data:
            df = self.data[entry]['data_XAFS']
            x = jnp.array(df['k'])
            y_xafs= jnp.array(df['XAFS'])
            xafs_list.append(y_xafs)
            k_list.append(x)
        
        for entry in self.data:
            df = self.data[entry]['data_XAFS_interp']
            x = jnp.array(df['K'])
            y_xafs= jnp.array(df['XAFS'])
            y_chik = jnp.array(df['Chi_k'])
            y_chik_k = jnp.array(df['Chi_k_k'])
            y_chik_k2 = jnp.array(df['Chi_k_k2'])


            xafs_interp.append(y_xafs)
            k_interp.append(x)
            chik_interp.append(y_chik)
            chik_k_interp.append(y_chik_k)
            chik_k2_interp.append(y_chik_k2)
    
        # normlaized normals
        for entry in self.data:
            df = self.data[entry]['data_norm_interp']
            y_norm = jnp.array(df['NORMAL_Normed'])
            x = jnp.array(df['eV'])
            full_XANES_y_list.append(y_norm)
            full_XANES_x_list.append(x)



        full_XANES_x = np.array(full_XANES_x_list).T
        full_XANES_y = np.array(full_XANES_y_list).T
        xafs = xafs_list
        k = k_list
        xafs_interp = xafs_interp
        k_interp = k_interp
        full_CHIK_x = np.array(k_interp).T
        full_CHIK_y = np.array(chik_interp).T
        full_CHIK_K_x = np.array(k_interp).T
        full_CHIK_K_y = np.array(chik_k_interp).T
        full_CHIK_K2_x = np.array(k_interp).T
        full_CHIK_K2_y = np.array(chik_k2_interp).T
        
        full_XAFS_interp_x = np.array(k_interp).T
        full_XAFS_interp_y = np.array(xafs_interp).T


        print("Finished collecting all data for .mat file.")

        print(f"unique elements: {set(element_list)}")
        print(f"Lenghth of E0_list: {len(E0_list)}")
        print(f"Shape of full_XANES_x: {full_XANES_x.shape}")
        print(f"Shape of full_XANES_y: {full_XANES_y.shape}")
        print(f"Shape of full_XAFS_interp_x: {full_XAFS_interp_x.shape}")
        print(f"Shape of full_XAFS_interp_y: {full_XAFS_interp_y.shape}")
        print(f"Shape of full_CHIK_x: {full_CHIK_x.shape}")
        print(f"Shape of full_CHIK_y: {full_CHIK_y.shape}")
        print(f"Shape of full_CHIK_K_x: {full_CHIK_K_x.shape}")
        print(f"Shape of full_CHIK_K_y: {full_CHIK_K_y.shape}")
        print(f"Shape of full_CHIK_K2_x: {full_CHIK_K2_x.shape}")
        print(f"Shape of full_CHIK_K2_y: {full_CHIK_K2_y.shape}")
        print(f"Shape of xafs: {len(xafs)}")
        print(f"Shape of k: {len(k)}")

        print("How many elements are in the element list and what are they?")
        print(f"Elements: {set(element_list)}")

        # 3. Print the breakdown of elements
        element_counts = Counter(element_list)
        print("\n" + "="*30)
        print("ELEMENT DISTRIBUTION")
        print("="*30)
        for element, count in element_counts.items():
            #single_E0 = [E0_list[i] for i in range(len(E0_list)) if element_list[i] == element][0]
            print(f"{element:<5}: {count} samples") #, E0 value: {single_E0}")
            #print(f"{element:<5}: {count} samples")
        print("="*30)
        print(f"Total samples: {len(element_list)}")
        
        # store everything in a dictionary
        mat_dict = {'ID': key_list
                    , 'Element': element_list
                    , 'Name': key_name
                    , 'Full_Xanes_u': full_XANES_y
                    , 'Full_Xanes_eV': full_XANES_x
                    , 'E0': E0_list
                    , 'XAFS': xafs # true not interpolated
                    , 'k': k # true not interpolated
                    , 'XAFS_interp': xafs_interp # for loss
                    , 'k_interp': k_interp  
                    , 'Full_XAFS_interp_u': full_XAFS_interp_y # for branch
                    , 'Full_XAFS_interp_k': full_XAFS_interp_x # for trunk
                    , 'Full_CHIK_u': full_CHIK_y
                    , 'Full_CHIK_k': full_CHIK_x
                    , 'Full_CHIK_K_u': full_CHIK_K_y
                    , 'Full_CHIK_K_k': full_CHIK_K_x
                    , 'Full_CHIK_K2_u': full_CHIK_K2_y
                    , 'Full_CHIK_K2_k': full_CHIK_K2_x
        }

        return mat_dict