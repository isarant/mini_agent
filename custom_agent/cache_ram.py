import time
import os
import pickle
import threading
import lz4.frame
from collections import OrderedDict
import datetime
import random
import hashlib
import logging



class DualLevelCache:
    def __init__(self, 
                 capacity_bytes_ram :int =None, 
                 capacity_bytes_disk : int =None, 
                 tmp_dir : str ='tmp', 
                 aging_factor : float =1e-3, 
                 cleanup_on_delete : bool =True,
                 use_dual_level_cache : bool =True,
                 logger: logging.Logger = None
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
        self.logger = logger if logger is not None else self.__print__
        self.logger.info(f"Init DualLevelCache")
        #self._load_existing_tmp_files()
    
        
    def __del__(self):
        if self.cleanup_on_delete:
            try:
                for fname in os.listdir(self.tmp_dir):
                    fpath = os.path.join(self.tmp_dir, fname)
                    if os.path.isfile(fpath):
                        os.remove(fpath)
                        self.logger.info(f"Delete File {fpath}")
            except Exception as e:
                self.logger.error(f"Warning during tmp cleanup on delete: {e}")
                

    # Load existing temporary files
    def _load_existing_tmp_files(self):
        now = time.time()
        for fname in random.shuffle(os.listdir(self.tmp_dir)):
            fpath = os.path.join(self.tmp_dir, fname)
            if not os.path.isfile(fpath):
                self.logger.warning(f"No find file {fpath} ")
                continue
            try:
                with open(fpath, 'rb') as f:
                    data = pickle.load(f)
                size = len(pickle.dumps(data))
                if self.current_bytes_disk + size <= self.capacity_bytes_disk:
                    self.disk_index[fname] = (1, now, size)
                    self.current_bytes_disk += size
                    self.logger.info(f"Load file {fpath} file size {size} files sizes on disk {self.current_bytes_disk}")
            except Exception as e:
                self.logger.error(f"Warning: failed to load file {fpath}: {e}")
    
    def create_filename_from_context(self,context : str, model_name : str)->str:
        hash_code = hashlib.md5(context.encode("utf-8")).hexdigest()
        folder= os.path.join(os.getcwd(),"cache")
        try:
            if not os.path.exists(folder):
                os.mkdir(folder)
            cache_file = os.path.join(folder, f"{hash_code}_{model_name}_kv_cache.pkl")
        except Exception as e:
            self.logger.error(f"Error {e}")
            cache_file = ""
        return cache_file
    
    # Get data from cache or load from disk
    def get_or_load(self, filename: str = None, decompress : bool =True):
        if  self.use_dual_level_cache == False:
            try:
                with open(filename, 'rb') as f:
                    compressed_data = f.read()
                    if decompress:
                        decompressed_data = lz4.frame.decompress(compressed_data)
                        raw_data = pickle.loads(decompressed_data)
                        self.logger.info(f"Load file {filename} use  decompres data {len(compressed_data)} to {len(decompressed_data)}")
                    else:
                        raw_data = pickle.loads(compressed_data)
                        self.logger.info(f"Load file {filename} without decompres data {len(compressed_data)}")
                return raw_data
            except Exception as e:
                self.logger.error(f"Error loading cache file {filename}: {e}")
                return None
            
        if self.capacity_bytes_ram is not None:
            key = os.path.basename(filename)
            if key in self.ram_cache:
                start_time = datetime.datetime.now()
                raw_data = self._get_from_ram(key)
                elapsed_time = datetime.datetime.now() - start_time
                self.logger.info(f"Time to load from RAM: {elapsed_time}")
                self.logger.info(f"Load file {filename} Use RAM Cache - Dual Level Cache ")
                return raw_data
            else:
                self.logger.warning(f"Loading cache for key: {key}")
                self.logger.warning(self.ram_cache)

            if self.capacity_bytes_disk is not None:
                disk_path = os.path.join(self.tmp_dir, key)
                if key in self.disk_index and os.path.exists(disk_path):
                    #data= threading.Thread(target=self._load_from_disk_to_ram, args=(key, disk_path), daemon=True).start()
                    start_time = time.time()
                    data= self._load_from_disk_to_ram(key, disk_path)
                    elapsed_time = time.time() - start_time
                    self.logeer.info(f"Time to load from Disk: {elapsed_time} ")
                    self.logger.info(f"Load file {filename} Use Temporary Disk Cache - Dual Level Cache ")
                    return data

                if not os.path.exists(filename):
                    self.logger.error(f"File {filename} does not exist.")
                    raise FileNotFoundError(f"File {filename} does not exist.")

        with open(filename, 'rb') as f:
            compressed_data = f.read()
            #raw_data = pickle.loads(lz4.frame.decompress(compressed_data))
            decompressed_data = lz4.frame.decompress(compressed_data)
            raw_data = pickle.loads(decompressed_data)
        if self.capacity_bytes_ram is not None:
            if self.capacity_bytes_disk is not None:
                threading.Thread(target=self.store_to_disk, args=(key, decompressed_data,None,False), daemon=True).start() 
            #self._store_to_disk(key, decompressed_data)
            threading.Thread(target=self._load_to_ram, args=(key, raw_data), daemon=True).start()
            #self._load_to_ram(key, raw_data)
        self.logger.info(f"Load file {filename}  Dual Level Cache  Without decompres data {len(compressed_data)}")
        return raw_data

    def _get_from_ram(self, key : str):
        data, freq, _, size = self.ram_cache[key]
        now = time.time()
        freq += 1
        self.ram_cache.move_to_end(key)
        self.ram_cache[key] = (data, freq, now, size)
        self.logger.info(f"Return Data from Ram key{key}") 
        return data

    def _load_from_disk_to_ram(self, key :str, disk_path :str):
        with open(disk_path, 'rb') as f:
            data = pickle.load(f)
        self._load_to_ram(key, data)
        self.logger.info(f"Load from disk to Ram Key {key} and return Data")
        return data

    def _load_to_ram(self, key:str, data:str ):
        with self.lock:
            size = len(pickle.dumps(data))
            self._ensure_ram_space(size)
            now = time.time()
            self.ram_cache[key] = (data, 1, now, size)
            self.current_bytes_ram += size
            self.logger.info(f"Load to RAM file {key} and Return Data")
            return data

    def store_to_disk(self, key :str =None, data :str = None, context :str =None, compress :bool =True):
        if self.use_dual_level_cache == False:
            if compress:
                data = lz4.frame.compress(pickle.dumps(data))
                with open(key, 'wb') as f:
                    f.write(data)
                    self.logger.info(f"Save file {key} with Compress")
            else:
                with open(key, 'wb') as f:
                    pickle.dump(data, f)
                    self.logger.info(f"Save file {key} with out Compress")
            if context is not None:
                with open(key.replace('.pkl','.txt'),'w') as f:
                    f.write(context)
            return 
        with self.lock:
            path :str = os.path.join(self.tmp_dir, key)
            size :int = len(pickle.dumps(data))
            #size= len(data)
            if size > self.capacity_bytes_disk:
                self.logger.warning(f"Not Save file {key} too large store")
                return  # too large to store

            self._ensure_disk_space(size)
            with open(path, 'wb') as f:
                #pickle.dump(data, f)
                f.write(data)
                self.logger.info(f"Save file {path}")

            now = time.time()
            self.disk_index[key] = (1, now, size)
            self.current_bytes_disk += size

    def _ensure_ram_space(self, required_size :int):
        while self.current_bytes_ram + required_size > self.capacity_bytes_ram:
            if not self.ram_cache:
                self.logger.error("Cannot free RAM space")
                raise MemoryError("Cannot free RAM space")
            oldest_key, (data, freq, last_access, size) = self.ram_cache.popitem(last=False)
            self.current_bytes_ram -= size

    def _ensure_disk_space(self, required_size :int):
        while self.current_bytes_disk + required_size > self.capacity_bytes_disk:
            if not self.disk_index:
                self.logger.error("Cannot free disk space")
                raise MemoryError("Cannot free disk space")
            worst_key = self._find_worst_disk_entry()
            if worst_key:
                self._remove_from_disk(worst_key)
            else:
                self.logger.error("No suitable file to evict from disk")
                raise MemoryError("No suitable file to evict from disk")

    def _remove_from_disk(self, key :str):
        path = os.path.join(self.tmp_dir, key)
        if os.path.exists(path):
            os.remove(path)
            self.logger.info(f"path")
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
            str_return = {
                'ram_entries': len(self.ram_cache),
                'ram_usage': self.current_bytes_ram,
                'ram_capacity': self.capacity_bytes_ram,
                'disk_entries': len(self.disk_index),
                'disk_usage': self.current_bytes_disk,
                'disk_capacity': self.capacity_bytes_disk
            }
            self.logger.info(str_return)
            return str_return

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
    
    