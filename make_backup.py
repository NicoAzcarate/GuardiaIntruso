import shutil
import os

def make_backup():
    output_filename = 'backup_fase3'
    # Base dir is current dir
    dir_name = '.'
    
    # Create zip
    # We want to exclude venv and logs ideally, but shutil.make_archive doesn't support ignore easily in older versions relative to 'root_dir'.
    # Easier: Use zipfile manually or just zip everything and let them delete venv? 
    # Venv is huge. 
    
    import zipfile
    
    print("Creando backup_fase3.zip ...")
    with zipfile.ZipFile(f'{output_filename}.zip', 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(dir_name):
            # Exclude venv and logs
            if 'venv' in root or 'logs' in root or '.git' in root or '__pycache__' in root:
                continue
                
            for file in files:
                if file.endswith('.zip') and 'backup' in file: continue # Don't zip self
                if file.endswith('.pyc'): continue
                
                file_path = os.path.join(root, file)
                # Arcname should be relative
                arcname = os.path.relpath(file_path, dir_name)
                zipf.write(file_path, arcname)
                print(f"Adding {arcname}")
                
    print("Backup completado: backup_fase3.zip")

if __name__ == "__main__":
    make_backup()
