import pickle, os
def save_cache(obj, filename="data/cache/processed.pkl"):
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename,"wb") as f: pickle.dump(obj,f)
def load_cache(filename="data/cache/processed.pkl"):
    if os.path.exists(filename):
        with open(filename,"rb") as f: return pickle.load(f)
    return None
