try:
    with open('server_new.log', 'r', encoding='utf-8', errors='replace') as f:
        lines = f.readlines()
        print("".join(lines[-20:]))
except Exception as e:
    print(f"Error reading log: {e}")
