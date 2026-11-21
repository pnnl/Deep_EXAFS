# %%
from prepare_TrainingData import DataProcessor
import os

# =============================================================================
# 1. SETUP RELATIVE PATHS
# =============================================================================
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    # Fallback if running inside a Jupyter Notebook
    BASE_DIR = os.getcwd()

REPO_ROOT = os.path.abspath(os.path.join(BASE_DIR, '..', '..'))

# Variables for file names
data_to_matfile = 'processed_data_v13' # pickle of all data

pkl_file = os.path.join(REPO_ROOT, 'data', 'interim', f"{data_to_matfile}.pkl")
mat_dir = os.path.join(REPO_ROOT, 'data', 'processed')
mat_file_path = os.path.join(mat_dir, 'DeepKAN_mat_file.mat')
plots_dir = os.path.join(REPO_ROOT, 'outputs', 'preprocessing', 'run_pipeline')

# Ensure the output directories exist
os.makedirs(mat_dir, exist_ok=True)
os.makedirs(plots_dir, exist_ok=True)


# %%
dp = DataProcessor(pkl_file)
dp.shift_norm() # shifts the data so that normalized data at E0 + 80 is 0, using normalized data.
dp.normalize_post_shift() # Normalizes the data after shifting, using the average of its own values between index 200 and 500.
dp.XAFS()# stores XAFS data


# %%
# ---- Check the data in the dp.data dictionary
import matplotlib.pyplot as plt
print(dp.data[0]['data_XAFS_interp'].head())

for i in range(len(dp.data.keys())):
    plt.plot(dp.data[i]['data_norm_interp']['eV'], dp.data[i]['data_norm_interp']['NORMAL'])
plt.xlabel('Energy (eV)')
plt.ylabel('Normalized Absorption')
plt.title(f'Interpolated Normalized Absorption Spectrum for Entry')
plt.grid(True)
plt.savefig(os.path.join(plots_dir, 'all_normal_interp.png'))
plt.close()


for i in range(len(dp.data.keys())):
    plt.plot(dp.data[i]['data_norm_interp']['eV'], dp.data[i]['data_norm_interp']['NORMAL_Normed'])
plt.xlabel('Energy (eV)')
plt.ylabel('Normalized Absorption')
plt.title(f'Interpolated Normalized Absorption Spectrum for Entry')
plt.grid(True)
plt.savefig(os.path.join(plots_dir, 'all_normal_normed_interp.png'))
plt.close()


for i in range(70,80):
    print(dp.data[i]['key_name'])

dp.data[0]['data_norm_interp'].head()
dp.data[0]['data_norm_interp'].shape
dp.data[1]['data_norm_interp'].head()
dp.data[0]['data_XAFS'].head()
dp.data[0]['data_XAFS']
dp.data[0]['data_XAFS'].iloc[130:150]
dp.data[0]['data_XAFS_interp'].shape
dp.data[0]['data_XAFS_interp'].head(20)
dp.data[0]['data_XAFS_interp'].iloc[0:50]
dp.data


test_dictionary = dp.data_summary()
print(test_dictionary.keys())
print(test_dictionary['XAFS'][0].shape)
print(test_dictionary['k'][0].shape)
print(test_dictionary['XAFS'][3].shape)
print(test_dictionary['k'][3].shape)
print(test_dictionary['k_interp'][3].shape)
print(test_dictionary['XAFS_interp'][3].shape)
print(test_dictionary['Full_XAFS_interp_u'][7].shape)
print(test_dictionary['Full_XAFS_interp_k'][7].shape)
print(test_dictionary['Full_Xanes_u'][7].shape)

# ------ end of checking the data in the dp.data dictionary

# Save the dp.data_summary() to a .mat file for loading in MATLAB
import scipy.io as sio
# version of final .mat file

sio.savemat(mat_file_path
            , dp.data_summary()
            , do_compression=True)

dp.data[0]['data_main'].head()
dp.data[0]['E0']
dp.data[0]['data_norm_interp'].head()


#important to loadmat with simplify_cells=True
# so as to get arrays instead of nested arrays.
# this is important for the XAFS data which is a list of arrays.
# otherwise, it is a list of lists of arrays.
mat_contents = sio.loadmat(mat_file_path, simplify_cells=True)


# ---- another check of the data in the .mat file
print(mat_contents.keys())
print(mat_contents['XAFS'][0].shape)
print(mat_contents['XAFS'][1].shape)
print(mat_contents['XAFS'][2].shape)
print(mat_contents['k'].shape)  
print(mat_contents['Full_XAFS_interp_u'][0].shape)
print(mat_contents['Full_XAFS_interp_k'][0].shape)
print(mat_contents['Name'])
print(dp.data[0]['data_XAFS_interp'].head())
print(dp.data[0]['data_main'][['eV', 'NORMAL']].to_string())

for i in range(5):
    plt.plot(dp.data[i]['data_XAFS_interp']['K'], dp.data[i]['data_XAFS_interp']['XAFS'])
plt.xlabel('k (1/Angstrom)')
plt.ylabel('XAFS')
plt.title(f'Interpolated XAFS Spectrum for First 5 Entries')
plt.grid(True)
plt.savefig(os.path.join(plots_dir, 'first_5_xafs_interp.png'))
plt.close()




# %%
