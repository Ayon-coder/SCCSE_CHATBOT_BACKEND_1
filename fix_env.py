import os

def fix_env():
    env_path = '.env'
    if not os.path.exists(env_path):
        print("No .env found")
        return

    print("Reading .env...")
    with open(env_path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()

    new_lines = []
    garbage_found = False
    
    for line in lines:
        cleaned_line = line
        
        # Check for the specific garbage strings I might have introduced
        # "27.0.0.1:5173", ",http://", etc.
        if 'localhost:5173' in line or '127.0.0.1:5173' in line:
            # If this line is JUST the garbage (not a variable definition), skip it
            if '=' not in line:
                print(f"Removing garbage line: {line.strip()}")
                garbage_found = True
                continue
            else:
                # If it's a variable definition (e.g. VAR=val,http://...), strip the garbage
                # Assuming the garbage starts with a comma if it was appended
                if ',http://localhost:5173' in line:
                    print(f"Cleaning line: {line.strip()}")
                    cleaned_line = line.split(',http://localhost:5173')[0] + '\n'
                    garbage_found = True
                elif 'CORS_ORIGINS' in line:
                     # Remove existing CORS line to replace it properly
                     print(f"Removing existing CORS line: {line.strip()}")
                     continue

        new_lines.append(cleaned_line)

    # Clean up trailing content if needed
    if new_lines and not new_lines[-1].endswith('\n'):
        new_lines[-1] += '\n'

    # Append the correct CORS_ORIGINS
    cors_line = "CORS_ORIGINS=http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173\n"
    new_lines.append(cors_line)
    
    print("Writing fixed .env...")
    with open(env_path, 'w', encoding='utf-8') as f:
        f.writelines(new_lines)
    
    print("Done.")

if __name__ == "__main__":
    fix_env()
