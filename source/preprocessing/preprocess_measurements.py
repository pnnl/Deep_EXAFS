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
raw_data_dir = os.path.join(REPO_ROOT, 'data', 'raw')

# Now build all paths relative to REPO_ROOT
file_inventory_path = os.path.join(raw_data_dir, 'file_inventory_anon.csv')
processed_data_path = os.path.join(REPO_ROOT, 'data', 'interim')
plots_dir = os.path.join(REPO_ROOT, 'outputs', 'preprocessing', 'preprocess_measurements')
local_base_path = raw_data_dir + os.sep

# Ensure the output directories exist
os.makedirs(processed_data_path, exist_ok=True)
os.makedirs(plots_dir, exist_ok=True)
# =============================================================================

# Read in the data and make a dictionary.
file_inventory = pd.read_csv(file_inventory_path)
print(f"File inventory loaded from {file_inventory_path}")
print(f"Columns in file inventory: {file_inventory.columns.tolist()}")
print(f"Number of rows in file inventory: {len(file_inventory)}")
# 1. Extract just the directory path from every row
dir_paths = file_inventory['filepath'].apply(lambda x: os.path.dirname(str(x)))

# Automatically count the occurrences of each unique directory
dir_counts = dir_paths.value_counts()

# Print each unique directory and its count exactly once
for dir_path, count in dir_counts.items():
    print(f"Directory: {dir_path}, Number of files: {count}")

# Version for the dictionary
version = 'v15'
data_list = file_inventory 
print(data_list.head(50))
print(data_list.shape)

# Print for each element the amount of files that are included and not included
element_counts = data_list.groupby('element')['included'].value_counts().unstack(fill_value=0)
print("Counts of included and not included files for each element:")
print(element_counts)


#_______________________________
#files = os.listdir(data_list)
print(f"Number of files files : {data_list.shape[0]}")
print(f"Number of files included: {(len(data_list[data_list['included'] == True]))}")


# this filtered list will be used to make the dictionary.  It will only include files that are marked as included in the file_inventory.csv
filtered_list = data_list[data_list['included'].astype(str).str.contains('True', case = False)].copy()
use_uid_as_key = 'filename' not in filtered_list.columns
print(f"Number of files marked as included: {len(filtered_list)}")

# if filename is not a column in filtered_list, use 'uid' instead
if 'filename' not in filtered_list.columns:
    print("Column 'filename' not found in filtered_list. Using 'uid' instead.")
    filtered_list['filename'] = filtered_list['uid']
else:
    print(f"Included files: {filtered_list['filename'].tolist()}")

if 'filename' not in filtered_list.columns:
    column_name = 'uid'
    print("Column 'filename' not found in filtered_list. Using 'uid' instead.")
else:
    column_name = 'filename'
    print(f"Included files: {filtered_list[column_name].tolist()}")

included_files = filtered_list[column_name].astype(str).tolist()
print(f"Total rows in filtered list: {len(filtered_list)}")
print("My columns are:", filtered_list.columns.tolist())
print(f"Number of files marked at True: {len(included_files)}")

# can we check to see if 'filename' has repeats?
for filename in included_files:
    if included_files.count(filename) > 1:
        print(f"Filename {filename} appears {included_files.count(filename)} times in the included files list.")



 
#########################################
# Make a dictionary for all the data
#########################################


def extract_spline_knots(filepath):
    """
    Extract spline knots from a .d file.
    Args:
        filepath (str): Path to the .d file.
    Returns:
        list: List of spline knots as floats.

    Extract spline knots from a .d file.
    Returns a sorted list of floats, or [] if none found.
    """
    with open(filepath, 'r') as f:
        # If the file literally starts with a bare "SPLINE" header, skip it.
        first = f.readline()
        if first and first.strip().upper() != "SPLINE":
            # we need to process this first line too
            # so rewind to start if it wasn't the bare header
            f.seek(0)

        for raw in f:
            line = raw.lstrip()  # handle indentation
            if not line.upper().startswith("SPLINE"):
                continue

            # Capture "(2)" etc first, then floats/ints like 2490 or 2490.0
            tokens = re.findall(r'\(\d+\)|\d+(?:\.\d+)?', line)
            # If this SPLINE line has no numbers, it's another header-ish line; skip it
            if not tokens:
                continue

            knots = []
            seen = set()
            for i, tok in enumerate(tokens):
                if re.fullmatch(r'\(\d+\)', tok):
                    # neighbor before
                    if i > 0 and re.fullmatch(r'\d+(?:\.\d+)?', tokens[i - 1]):
                        val = float(tokens[i - 1])
                        if val not in seen:
                            seen.add(val); knots.append(val)
                    # neighbor after
                    if i + 1 < len(tokens) and re.fullmatch(r'\d+(?:\.\d+)?', tokens[i + 1]):
                        val = float(tokens[i + 1])
                        if val not in seen:
                            seen.add(val); knots.append(val)

            if knots:
                return sorted(knots)

    return []



def extract_E0(filepath):
    """
    Extract E0 value from a .d file.
    Args:
        filepath (str): Path to the .d file.
    Returns:
        float: E0 value.
    """
    with open(filepath, 'r') as f:
        for line in f:
            stripped = line.strip()  # remove leading/trailing whitespace
            if stripped.startswith("E0"):
                tokens = re.findall(r'\d+\.\d+', stripped)
                if tokens:
                    return float(tokens[0])
    return None

all_data = {}
 
included_filepaths = filtered_list['filepath'].astype(str).tolist()
for original_path in included_filepaths:
        if original_path.lower().endswith('.d'):
            file_path = os.path.join(raw_data_dir, original_path.lstrip('/\\'))
            filename = os.path.basename(file_path)
            #key = filename.removesuffix('.d').removesuffix('.D')
            if use_uid_as_key:
                key = filtered_list.loc[filtered_list['filepath'] == original_path, 'uid'].values[0] # use uid as key if filename is not available
            else:
                key = filename.removesuffix('.d').removesuffix('.D')
            if not os.path.exists(file_path):
                print(f"File {file_path} does not exist, skipping.")
                continue

            knots = extract_spline_knots(file_path)
            E0 = extract_E0(file_path)
            
            
            # --- Find line where header starts with EV K ---
            with open(file_path, 'r') as f:
                lines = f.readlines()

            data_start = None
            for i, line in enumerate(lines):
                parts = line.strip().split()
                if len(parts) >= 2 and parts[0] == "EV" and parts[1].upper().startswith("K"):
                    data_start = i
                    break

            if data_start is None:
                print(f"No 'EV K' header found in {filename}, skipping.")
                continue

            # --- Read from the line after "EV K" ---
            df = pd.read_csv(file_path, skiprows=data_start + 1, header=None)
            df.columns = ['eV', 'K', 'IO', 'RAW', 'BACKGROUND', 'NORMAL', 'SPLINE', 'XAFS']


            
            # if last value in 'K' column is less than 11.650, skip the file -> don't know why I choose 11.650
            if df['K'].iloc[-1] < 12:#11.650:
                print(f"Skipping file {filename} due to insufficient K range: {df['K'].iloc[-1]}")
                continue
            
            mask = df['K'] < 12.0
            df_kxafs = df.loc[mask, ['K', 'XAFS']].reset_index(drop=True)
            
            df_main = df.drop(columns=['K', 'XAFS']).copy()

            # Store the data in the dictionary
            all_data[key] = {
                'data_full': df,
                'data_main': df_main, 
                'data_kxafs': df_kxafs,
                'E0': E0,
                'true_knots': knots
            }





# how many keys in the dictionary?
print(f"Keys in all_data: {len(all_data.keys())}")



# Save the dictionary to a pickle file
with open(os.path.join(processed_data_path, f'combined_data_{version}.pkl'), 'wb') as f:
    pickle.dump(all_data, f)

# Reload the pickle file and print the keys to verify
with open(os.path.join(processed_data_path, f'combined_data_{version}.pkl'), 'rb') as f:
    loaded_data = pickle.load(f)

print(f"Keys in reloaded combined_data: {len(loaded_data.keys())}")
for key in loaded_data.keys():
    print(f"{key}: E0 = {loaded_data[key]['E0']}, Number of knots = {len(loaded_data[key]['true_knots'])}")

# print what info is stored in each key of combined_data
for key in loaded_data.keys():
    print(f"Key: {key}")
    print(f"  E0: {loaded_data[key]['E0']}")
    print(f"  Number of knots: {len(loaded_data[key]['true_knots'])}")
    print(f"  Data columns: {loaded_data[key]['data_main'].columns.tolist()}")
    print(f" Data shape: {loaded_data[key]['data_main'].shape}")
    print(f"  Data shape: {loaded_data[key]['data_kxafs'].columns.tolist()}")
    print(f" Data shape: {loaded_data[key]['data_kxafs'].shape}")

# are there any keys with no knots?
no_knots = [key for key in loaded_data.keys() if not loaded_data[key]['true_knots']]
print(f"Keys with no knots: {no_knots}")

# are there any keys with no E0?
no_E0 = [key for key in loaded_data.keys() if loaded_data[key]['E0'] is None]
print(f"Keys with no E0: {no_E0}")
print(f"Number of keys with no E0: {len(no_E0)}")




# count of keys in combined_data
print(f"Total number of keys in loaded_data: {len(loaded_data.keys())}")

for i in range(len(loaded_data.keys())):
    key = list(loaded_data.keys())[i]
    plt.figure(figsize=(10, 6))
    plt.plot(loaded_data[key]['data_kxafs']['K'], loaded_data[key]['data_kxafs']['XAFS'], label='XAFS')
    plt.xlabel('K (1/Angstrom)')
    plt.ylabel('XAFS')
    plt.title(f'XAFS vs K for {key}, {i+1}')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(plots_dir, f'{key}_xafs.png'))
    plt.close()




