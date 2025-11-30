import os
import zipfile
import subprocess
import sys

DATA_DIR = os.path.join("data", "raw")
KAGGLE_DATASET = "scipygaurav/15k-chest-xray-images-covid19"

def ensure_dirs():
    """Ensures the raw data directory exists."""
    os.makedirs(DATA_DIR, exist_ok=True)
    print(f"Directory '{DATA_DIR}' ensured.")

def download_from_kaggle_with_progress():
    """
    Downloads the dataset using the Kaggle CLI via subprocess to display progress.
    The Kaggle CLI automatically handles authentication and shows a progress bar.
    """
    print(f"Starting download of dataset: {KAGGLE_DATASET}...")

    command = [
        "kaggle",
        "datasets",
        "download",
        "-d", KAGGLE_DATASET,
        "-p", DATA_DIR
    ]

    try:
        subprocess.run(
            command,
            check=True,
            stdout=sys.stdout,
            stderr=sys.stderr
        )
        print("\nDownload finished successfully.")

    except FileNotFoundError:
        print("\nERROR: 'kaggle' command not found.")
        print("Please ensure the Kaggle CLI is installed (pip install kaggle) and in your system PATH.")
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"\nERROR: Kaggle CLI failed with exit code {e.returncode}.")
        print("Please check your authentication (kaggle.json) and dataset permissions.")
        sys.exit(1)

def unzip_latest_zip():
    """Finds the expected zip file, extracts its contents, and shows simple progress."""
    
    zip_filename = KAGGLE_DATASET.split('/')[-1] + ".zip"
    zip_path = os.path.join(DATA_DIR, zip_filename)

    if not os.path.exists(zip_path):
        print(f"Error: Expected ZIP file not found at {zip_path}. Cannot unzip.")
        return

    print(f"\nStarting unzip of: {zip_path}")
    
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            file_list = zf.infolist()
            total_files = len(file_list)
            
            for i, member in enumerate(file_list):
                zf.extract(member, DATA_DIR)
                print(f"Unzipping progress: {i + 1}/{total_files} files extracted.", end='\r')
        
        print(" " * 60, end='\r')
        print("Unzip complete.")

    except zipfile.BadZipFile:
        print(f"Error: The file {zip_path} is not a valid ZIP file or is incomplete.")
    except Exception as e:
        print(f"An unexpected error occurred during unzipping: {e}")

def main():
    """Main execution function."""
    ensure_dirs()
    download_from_kaggle_with_progress() 
    unzip_latest_zip()

if __name__ == "__main__":
    main()