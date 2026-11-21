# %%
import os
import scipy.io
import pandas as pd
import jax
import jax.numpy as jnp
import re
import pickle
import matplotlib.pyplot as plt
import numpy as np

# =============================================================================
# 1. SETUP RELATIVE PATHS
# =============================================================================
# Get the directory where this script/notebook is currently located (source/preprocessing/)
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    # Fallback if running inside a Jupyter Notebook where __file__ is not defined
    BASE_DIR = os.getcwd()

REPO_ROOT = os.path.abspath(os.path.join(BASE_DIR, '..', '..'))

# Input and output intermediate pickles both live under data/interim/
combined_pkl_file = os.path.join(REPO_ROOT, 'data', 'interim') + os.sep
processed_data_path = os.path.join(REPO_ROOT, 'data', 'interim') + os.sep
edge_hld_path = os.path.join(REPO_ROOT, 'data', 'raw', 'edge.hld')
plots_dir = os.path.join(REPO_ROOT, 'outputs', 'preprocessing', 'combine_measurements')

# Ensure the output directories exist
os.makedirs(processed_data_path, exist_ok=True)
os.makedirs(plots_dir, exist_ok=True)


combined_data_version = 'v15'
processing_data = 'processed_data_v13'

# load the data from the pickle file
with open(os.path.join(combined_pkl_file, f'combined_data_{combined_data_version}.pkl'), 'rb') as f:
    loaded_data = pickle.load(f)


# Print the keys of the loaded data
print("Keys in loaded data:", loaded_data.keys())
print(len(loaded_data.keys()))
# Look at the first key and its data
key_1 = list(loaded_data.keys())[0]
print(f"First key: {key_1}")
print(f"Data Xafs for first key:\n{loaded_data[key_1]['data_kxafs'].head()}")
print(f"Data main for first key:\n{loaded_data[key_1]['data_main'].head()}")
print(f"Data for first key:\n{loaded_data[key_1]['data_full'].head()}")
print(f"E0 for first key: {loaded_data[key_1]['E0']}")
print(f"True knots for first key: {loaded_data[key_1]['true_knots']}")

key_list = []
for key in loaded_data.keys():
    key_list.append(key)
print("Number of keys in loaded_data:", len(key_list))

#plot all data keys 10 at a time
for i, (key, value) in enumerate(loaded_data.items()):
    if i % 10 == 0:
        plt.figure(figsize=(10, 6))
    plt.plot(value['data_main']['eV'], value['data_main']['NORMAL'], label=key)
    if (i + 1) % 10 == 0 or i == len(loaded_data) - 1:
        plt.xlabel('Energy (eV)')
        plt.ylabel('X-ray Absorption Coefficient (.nor)')
        plt.title('X-ray Absorption Coefficient vs Energy for Multiple Samples')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(plots_dir, f'raw_batch_{i // 10:03d}.png'))
        plt.close()

hld = pd.read_csv(edge_hld_path, delim_whitespace=True, header=None)
hld.columns = ["Index", "Element", "E0"] + [f"extra_{i}" for i in range(hld.shape[1] - 3)]
# first, find and replace the E0 values that in the dictionary
# with the closest E0 value in the hld file.
# then remove any dictionary keys that have E0 values lower than
# Mn 6539.0 and higher than Zn 9660.7.
#    Mn   6539.0 
#    Fe   7111.3
#    Co   7709.5
#    Ni   8331.6
#    Cu   8980.3
#    Zn   9660.7 

print(hld)
elements = hld['Element'].tolist()
E0_values = hld['E0'].tolist()
element_E0_dict = dict(zip(elements, E0_values))
print(element_E0_dict)

# function to find closest E0 value
def find_closest_E0(E0, E0_list):
    return min(E0_list, key=lambda x: abs(x - E0))  # Find the closest E0 value 
                                                    # in the list to the given E0

# %%
# loop through loaded_data and update E0 values
updated_data = {}
excluded_data = []
high_k_alerts = []
for key, value in loaded_data.items():
    original_E0 = value['E0']
    print(f"Processing {key} with original E0: {original_E0}")
    closest_E0 = find_closest_E0(original_E0, E0_values)
    closest_element = hld.loc[hld['E0'] == closest_E0, 'Element'].values[0]
    print(f"{key}: Closest E0 in .hld file = {closest_E0}, \n Element = {closest_element}")
    # find the value in k column associated with the closest_E0 value in the .hld file
    # this is just a check to make sure k values make sense
    # around the .d file E0 value.
    energy_values = value['data_main']['eV'].values
    closest_e_index = (np.abs(energy_values - original_E0)).argmin()
    k_value = value['data_full']['K'].values[closest_e_index]  # find k value at the index of closest E0 (.d E0) in the .d file data
    print(f"Closest eV in data_main to .d File E0: {energy_values[closest_e_index]}, \n K value at closest E0: {k_value}")
    # flag if K value at closest E0 is more that 0.5
    if k_value > 0.5:
        print(f"--> ALERT: K value at closest E0 is {k_value}, which is greater than 0.5 for {key}. ")
        high_k_alerts.append({'key': key, 'original_E0': original_E0, 'closest_E0': closest_E0, 'element': closest_element, 'k_value': k_value})
        excluded_data.append({'key': key, 'original_E0': original_E0, 'closest_E0': closest_E0, 'element': closest_element})
        continue # skip this key if K value is too high at closest E0 and not added to updated_data
    if 6539.0 <= closest_E0 <= 9660.7:  # Keep only if within Mn to Zn range
        # This is adding the element we want to the dictionary for each key.
        value['Element'] = closest_element # need to find element, so using closest_element for that. 
        updated_data[key] = value
    else:
        excluded_data.append({'key': key, 'original_E0': original_E0, 'closest_E0': closest_E0, 'element': closest_element})
        print(f"Excluding {key} with E0: {closest_E0} (Element: {closest_element}) - outside Mn to Zn range.")


print(len(updated_data))

print(len(excluded_data))
# print the informaiton in this dictionary in a nice view
for entry in excluded_data:
    print(f"Excluded key: {entry['key']}, Original E0: {entry['original_E0']}, Closest E0: {entry['closest_E0']}, Element: {entry['element']}")

print(f"Number of entries after filtering: {len(updated_data)}")
print(f"Unique elements in updated data: {set(value['Element'] for value in updated_data.values())}")

# print all the E0 values in filtered loaded_data
print("E0 values in filtered loaded_data:")
for key in updated_data.keys():
    print(f"{key}: {updated_data[key]['E0']}, Element: {updated_data[key]['Element']}")


# Revise the dataframes to only have eV, NORMAL, Spline columns
for key in updated_data.keys():
    df = updated_data[key]['data_full']
    # Keep only the eV, NORMAL, SPLINE, K and XAFS columns
    df = df[['eV', 'K', 'NORMAL', 'SPLINE', 'XAFS']]
    updated_data[key]['data_full'] = df
    print(f"Revised dataframe for {key}:\n", df.head())

# make each key into a dictionary entry 
for key in updated_data.keys():
    updated_data[key]['key_name'] = key


for key in updated_data.keys():
    print(updated_data[key]['key_name'])


# make each key an integer list starting from 0
updated_data = {i: updated_data[key] for i, key in enumerate(updated_data.keys())}
print("Number Data keys after re-indexing:", len(updated_data.keys()))
# save data to a pickle file

for i, (key, value) in enumerate(updated_data.items()):
    if i % 10 == 0:
        plt.figure(figsize=(10, 6))
    plt.plot(value['data_main']['eV'], value['data_main']['NORMAL'], label=key)
    if (i + 1) % 10 == 0 or i == len(updated_data) - 1:
        plt.xlabel('Energy (eV)')
        plt.ylabel('X-ray Absorption Coefficient (.nor)')
        plt.title('X-ray Absorption Coefficient vs Energy for Multiple Samples')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(plots_dir, f'filtered_batch_{i // 10:03d}.png'))
        plt.close()

# %%
#plot for key == 1
plt.figure(figsize=(10, 6))
plt.plot(updated_data[1]['data_main']['eV'], updated_data[1]['data_main']['NORMAL'], label=updated_data[1]['key_name'])
plt.xlabel('Energy (eV)')
plt.ylabel('X-ray Absorption Coefficient (.nor)')
plt.title(f"X-ray Absorption Coefficient vs Energy for {updated_data[1]['key_name']}")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(plots_dir, 'sample_1_normal_vs_eV.png'))
plt.close()

# plot the XAFS for key == 1
plt.figure(figsize=(10, 6))
plt.plot(updated_data[1]['data_full']['K'], updated_data[1]['data_full']['XAFS'], label=updated_data[1]['key_name'])
plt.xlabel('K (Å⁻¹)')
plt.ylabel('XAFS')
plt.title(f"XAFS vs K for {updated_data[1]['key_name']}")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(plots_dir, 'sample_1_xafs_vs_k.png'))
plt.close()

# plot XAFS for key == 1, but only up to k = 12
plt.figure(figsize=(10, 6))
plt.plot(updated_data[1]['data_full']['K'], updated_data[1]['data_full']['XAFS'], label=updated_data[1]['key_name'])
plt.xlim(0, 12)
plt.ylim(-6,6)
plt.xlabel('K (Å⁻¹)')
plt.ylabel('XAFS')
plt.title(f"XAFS vs K (up to K=12) for {updated_data[1]['key_name']}")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(plots_dir, 'sample_1_xafs_vs_k12.png'))
plt.close()


# %%
with open(os.path.join(processed_data_path, f'{processing_data}.pkl'), 'wb') as f:
    pickle.dump(updated_data, f)

# reload pickle file
# open the final_data.pkl file and print the keys
with open(os.path.join(processed_data_path, f'{processing_data}.pkl'), 'rb') as f:
    data_loaded = pickle.load(f)

print("Keys in reloaded data_10:", data_loaded.keys())
print(data_loaded[0]['data_main'].head())
print(data_loaded[0]['E0'])
print(data_loaded[0]['key_name'])
print(data_loaded[0]['Element'])
print(data_loaded[0])

print(f"One key example with all info:\n{data_loaded[0]}")

# %%
