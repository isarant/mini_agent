import time
import os
import pickle
import threading
import lz4.frame
from collections import OrderedDict
import datetime
import random


class DualLevelCache:
    def __init__(self, 
                 capacity_bytes_ram :int =None, 
                 capacity_bytes_disk : int =None, 
                 tmp_dir : str ='tmp', 
                 aging_factor : float =1e-3, 
                 cleanup_on_delete : bool =True,
                 use_dual_level_cache : bool =True
                ) :  
        self.capacity_bytes_ram : int = capacity_bytes_ram
        self.capacity_bytes_disk : int = capacity_bytes_disk
        self.use_dual_level_cache : bool = use_dual_level_cache
        self.aging_factor : float = aging_factor
        self.cleanup_on_delete : bool = cleanup_on_delete
        self.ram_cache : OrderedDict = OrderedDict()  # key: (data, freq, last_access, size)
        self.disk_index : dict = {}  # key: (freq, last_access, size)
        self.current_bytes_ram : int = 0
        self.current_bytes_disk : int = 0
        self.tmp_dir : str = tmp_dir
        os.makedirs(self.tmp_dir, exist_ok=True)
        self.lock : threading.Lock = threading.Lock()
        #self._load_existing_tmp_files()

    def __del__(self):
        if self.cleanup_on_delete:
            try:
                for fname in os.listdir(self.tmp_dir):
                    fpath = os.path.join(self.tmp_dir, fname)
                    if os.path.isfile(fpath):
                        os.remove(fpath)
            except Exception as e:
                print(f"Warning during tmp cleanup on delete: {e}")

    # Load existing temporary files
    def _load_existing_tmp_files(self):
        now = time.time()
        for fname in random.shuffle(os.listdir(self.tmp_dir)):
            fpath = os.path.join(self.tmp_dir, fname)
            if not os.path.isfile(fpath):
                continue
            try:
                with open(fpath, 'rb') as f:
                    data = pickle.load(f)
                size = len(pickle.dumps(data))
                if self.current_bytes_disk + size <= self.capacity_bytes_disk:
                    self.disk_index[fname] = (1, now, size)
                    self.current_bytes_disk += size
            except Exception as e:
                print(f"Warning: failed to load file {fpath}: {e}")

    # Get data from cache or load from disk
    def get_or_load(self, filename: str = None, decompress : bool =True):
        if  self.use_dual_level_cache == False:
            try:
                with open(filename, 'rb') as f:
                    compressed_data = f.read()
                    if decompress:
                        decompressed_data = lz4.frame.decompress(compressed_data)
                        raw_data = pickle.loads(decompressed_data)
                    else:
                        raw_data = pickle.loads(compressed_data)
                return raw_data
            except Exception as e:
                print(f"Error loading cache file {filename}: {e}")
                return None
            
        if self.capacity_bytes_ram is not None:
            key = os.path.basename(filename)
            if key in self.ram_cache:
                start_time = datetime.datetime.now()
                raw_data = self._get_from_ram(key)
                elapsed_time = datetime.datetime.now() - start_time
                print(f"Time to load from RAM: {elapsed_time}")
                return raw_data
            else:
                print(f"Loading cache for key: {key}")
                print(self.ram_cache)

            if self.capacity_bytes_disk is not None:
                disk_path = os.path.join(self.tmp_dir, key)
                if key in self.disk_index and os.path.exists(disk_path):
                    #data= threading.Thread(target=self._load_from_disk_to_ram, args=(key, disk_path), daemon=True).start()
                    start_time = time.time()
                    data= self._load_from_disk_to_ram(key, disk_path)
                    elapsed_time = time.time() - start_time
                    print(f"Time to load from Disk: {elapsed_time} ")
                    return data

                if not os.path.exists(filename):
                    raise FileNotFoundError(f"File {filename} does not exist.")

        with open(filename, 'rb') as f:
            compressed_data = f.read()
            #raw_data = pickle.loads(lz4.frame.decompress(compressed_data))
            decompressed_data = lz4.frame.decompress(compressed_data)
            raw_data = pickle.loads(decompressed_data)
        if self.capacity_bytes_ram is not None:
            if self.capacity_bytes_disk is not None:
                threading.Thread(target=self._store_to_disk, args=(key, decompressed_data), daemon=True).start() 
            #self._store_to_disk(key, decompressed_data)
            threading.Thread(target=self._load_to_ram, args=(key, raw_data), daemon=True).start()
            #self._load_to_ram(key, raw_data)
        return raw_data

    def _get_from_ram(self, key):

        data, freq, _, size = self.ram_cache[key]
        now = time.time()
        freq += 1
        self.ram_cache.move_to_end(key)
        self.ram_cache[key] = (data, freq, now, size)
        return data

    def _load_from_disk_to_ram(self, key, disk_path):
        with open(disk_path, 'rb') as f:
            data = pickle.load(f)

        self._load_to_ram(key, data)
        return data

    def _load_to_ram(self, key, data):
        with self.lock:
            size = len(pickle.dumps(data))
            self._ensure_ram_space(size)
            now = time.time()
            self.ram_cache[key] = (data, 1, now, size)
            self.current_bytes_ram += size
            return data

    def store_to_disk(self, key=None, data= None, compress=True):
        if self.use_dual_level_cache == False:
            if compress:
                data = lz4.frame.compress(pickle.dumps(data))
                with open(key, 'wb') as f:
                    f.write(data)
            else:
                with open(key, 'wb') as f:
                    pickle.dump(data, f)
            return 
        with self.lock:
            path = os.path.join(self.tmp_dir, key)
            #size = len(pickle.dumps(data))
            size= len(data)
            if size > self.capacity_bytes_disk:
                return  # too large to store

            self._ensure_disk_space(size)
            with open(path, 'wb') as f:
                #pickle.dump(data, f)
                f.write(data)

            now = time.time()
            self.disk_index[key] = (1, now, size)
            self.current_bytes_disk += size

    def _ensure_ram_space(self, required_size):
        while self.current_bytes_ram + required_size > self.capacity_bytes_ram:
            if not self.ram_cache:
                raise MemoryError("Cannot free RAM space")
            oldest_key, (data, freq, last_access, size) = self.ram_cache.popitem(last=False)
            self.current_bytes_ram -= size

    def _ensure_disk_space(self, required_size):
        while self.current_bytes_disk + required_size > self.capacity_bytes_disk:
            if not self.disk_index:
                raise MemoryError("Cannot free disk space")
            worst_key = self._find_worst_disk_entry()
            if worst_key:
                self._remove_from_disk(worst_key)
            else:
                raise MemoryError("No suitable file to evict from disk")

    def _remove_from_disk(self, key):
        path = os.path.join(self.tmp_dir, key)
        if os.path.exists(path):
            os.remove(path)
        size = self.disk_index[key][2]
        self.current_bytes_disk -= size
        del self.disk_index[key]

    def _find_worst_disk_entry(self):
        now = time.time()
        worst_score = float('inf')
        worst_key = None
        for key, (freq, last_access, size) in self.disk_index.items():
            score = (freq + self.aging_factor * (now - last_access)) / max(size, 1)
            if score < worst_score:
                worst_score = score
                worst_key = key
        return worst_key

    def get_stats(self):
        with self.lock:
            return {
                'ram_entries': len(self.ram_cache),
                'ram_usage': self.current_bytes_ram,
                'ram_capacity': self.capacity_bytes_ram,
                'disk_entries': len(self.disk_index),
                'disk_usage': self.current_bytes_disk,
                'disk_capacity': self.capacity_bytes_disk
            }

    def reset(self):
        with self.lock:
            self.ram_cache.clear()
            self.disk_index.clear()
            self.current_bytes_ram = 0
            self.current_bytes_disk = 0
            for fname in os.listdir(self.tmp_dir):
                fpath = os.path.join(self.tmp_dir, fname)
                if os.path.isfile(fpath):
                    os.remove(fpath)
    
    