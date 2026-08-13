import time
import lz4.frame
import threading
import os
import pickle
import datetime


class Cache_Ram:
    def __init__(self, capacity_bytes, aging_factor=1e-3):
        self.capacity_bytes = capacity_bytes
        self.aging_factor = aging_factor
        self.cache = {}  # key: (compressed_data, freq, last_access, size)
        self.current_bytes = 0
        self.lock = threading.Lock()
        self.last_cache = None  # (data, freq, last_access, size, key)
        self.read_files = 0
        self.reject_files = 0
        self.get_files = 0

    def get_or_load(self, filename):
        key = filename
        if key in self.cache:

            return self.get_file(key)

        # Αν δεν υπάρχει, διαβάζουμε από δίσκο
        if not os.path.exists(filename):
            raise FileNotFoundError(f"File {filename} does not exist.")

        start_datetime = datetime.datetime.now()
        with open(filename, 'rb') as f:
            compressed_data = f.read()
            raw_data = pickle.loads(lz4.frame.decompress(compressed_data))
        
        self.read_files += 1
        self.get_files += 1
        print(f"Cache read from disk in {datetime.datetime.now() - start_datetime}")
        # Αποθηκεύουμε στο cache
        start_datetime = datetime.datetime.now()
        self._store_data(key, compressed_data)
        print(f"Cache stored in memory in {datetime.datetime.now() - start_datetime}")
        return raw_data

    def get_file(self, key):

        with self.lock:
            start_datetime = datetime.datetime.now()
            if key not in self.cache:
                return None
            
            data, freq, _, size = self.cache[key]
            now = time.time()
            freq += 1
            self.cache[key] = (data, freq, now, size)
            
            # Last cache optimization - αποφεύγουμε αποσυμπίεση αν είναι το ίδιο αρχείο
            if self.last_cache is not None and self.last_cache[4] == key:
                # Ενημερώνουμε τα stats στο cached αντικείμενο
                self.last_cache = (self.last_cache[0], freq, now, size, key)
                print(f"Cache last cache for {key} in {datetime.datetime.now() - start_datetime}")
                return self.last_cache[0]
            
            # Αποσυμπίεση και αποθήκευση στο last_cache
            result = pickle.loads(lz4.frame.decompress(data))
            self.last_cache = (result, freq, now, size, key)
            self.get_files += 1
            print(f"Cache loaded from memory in {datetime.datetime.now() - start_datetime}")
            start_datetime_tmp = datetime.datetime.now()
            with open('aaa.bin', 'wb') as f:
                pickle.dump(result, f)
            print(f"Cache saved to aaa.bin size: {os.path.getsize('aaa.bin')} ")
            print(f"Cache saved to aaa.bin in {datetime.datetime.now() - start_datetime_tmp} ")
            start_datetime_tmp = datetime.datetime.now()
            with open('aaa.bin', 'rb') as f:
                ss = pickle.load(f)
            print(f"Cache loaded from aaa.bin in {datetime.datetime.now() - start_datetime_tmp}")
            
            return result

    def reset(self):
        """Καθαρίζει ολόκληρη την cache από τη μνήμη."""
        with self.lock:
            self.cache.clear()
            self.current_bytes = 0
            self.last_cache = None

    def _compress_and_store(self, key, raw_data):
        """Συμπιέζει raw data και τα αποθηκεύει στο cache."""
        compressed = lz4.frame.compress(pickle.dumps(raw_data))
        self._store_data(key, compressed)
    
    def _store_data(self, key, compressed_data):
        """Αποθηκεύει συμπιεσμένα δεδομένα στο cache."""
        size = len(compressed_data)
        if size > self.capacity_bytes:
            return  # Πολύ μεγάλο για το cache

        with self.lock:
            # Αν το key υπάρχει ήδη, αφαιρούμε το παλιό
            if key in self.cache:
                self._remove_key(key)

            try:
                # Εξασφαλίζουμε ότι υπάρχει χώρος
                self._ensure_space(size)
                
                # Αποθηκεύουμε το νέο entry
                now = time.time()
                self.cache[key] = (compressed_data, 1, now, size)
                self.current_bytes += size
                
            except MemoryError:
                pass  # Αν δεν γίνεται, απλώς δεν το αποθηκεύουμε

    def _remove_key(self, key):
        """Αφαιρεί ένα key από το cache."""
        if key in self.cache:
            size = self.cache[key][3]
            self.current_bytes -= size
            del self.cache[key]
            self.reject_files += 1
            
            # Καθαρίζουμε το last_cache αν χρειαστεί
            if self.last_cache and self.last_cache[4] == key:
                self.last_cache = None

    def _ensure_space(self, required_size):
        """
        Απλή και αποδοτική μέθοδος για εξασφάλιση χώρου.
        Χρησιμοποιεί O(n) σάρωση που είναι γρήγορη για μικρά-μεσαία cache.
        """
        while self.current_bytes + required_size > self.capacity_bytes:
            if not self.cache:
                raise MemoryError("Cannot make enough room in cache.")
            
            # Βρίσκουμε το χειρότερο entry με μια απλή σάρωση
            worst_key = self._find_worst_entry()
            if worst_key:
                self._remove_key(worst_key)
            else:
                raise MemoryError("Cannot find entry to evict.")

    def _find_worst_entry(self):
        """
        Βρίσκει το entry με το χαμηλότερο score για eviction.
        Χαμηλότερο score = πιο πιθανό να αφαιρεθεί.
        """
        if not self.cache:
            return None
        
        now = time.time()
        worst_key = None
        worst_score = float('inf')
        
        for key, (data, freq, last_access, size) in self.cache.items():
            # Υπολογισμός score: συχνότητα + πρόσφατη χρήση / μέγεθος
            # Υψηλότερο score = καλύτερο entry (κρατάμε)
            score = (freq + self.aging_factor * (now - last_access)) / max(size, 1)
            
            if score < worst_score:
                worst_score = score
                worst_key = key
        
        return worst_key

    def _calculate_entry_score(self, key, current_time=None):
        """Υπολογίζει το score ενός entry."""
        if key not in self.cache:
            return 0
        
        if current_time is None:
            current_time = time.time()
        
        _, freq, last_access, size = self.cache[key]
        return (freq + self.aging_factor * (current_time - last_access)) / max(size, 1)

    def get_stats(self):
        """Επιστρέφει λεπτομερή στατιστικά για το cache."""
        with self.lock:
            total_accesses = self.get_files
            cache_hits = total_accesses - self.read_files
            hit_ratio = (cache_hits / max(total_accesses, 1)) * 100
            
            return {
                'cache_entries': len(self.cache),
                'current_bytes': self.current_bytes,
                'capacity_bytes': self.capacity_bytes,
                'utilization_percent': (self.current_bytes / self.capacity_bytes) * 100,
                'read_from_disk': self.read_files,
                'evicted_files': self.reject_files,
                'total_accesses': self.get_files,
                'cache_hits': cache_hits,
                'hit_ratio_percent': hit_ratio,
                'has_last_cache': self.last_cache is not None
            }

    def get_entry_info(self, key):
        """Επιστρέφει πληροφορίες για ένα συγκεκριμένο entry."""
        with self.lock:
            if key not in self.cache:
                return None
            
            data, freq, last_access, size = self.cache[key]
            now = time.time()
            
            return {
                'key': key,
                'frequency': freq,
                'last_access': last_access,
                'age_seconds': now - last_access,
                'size_bytes': size,
                'score': self._calculate_entry_score(key, now)
            }

    def list_entries(self, sort_by='score', reverse=True):
        """
        Επιστρέφει λίστα με όλα τα entries ταξινομημένα.
        sort_by: 'score', 'frequency', 'age', 'size'
        """
        with self.lock:
            entries = []
            now = time.time()
            
            for key in self.cache:
                info = self.get_entry_info(key)
                if info:
                    entries.append(info)
            
            # Ταξινόμηση
            if sort_by == 'score':
                entries.sort(key=lambda x: x['score'], reverse=reverse)
            elif sort_by == 'frequency':
                entries.sort(key=lambda x: x['frequency'], reverse=reverse)
            elif sort_by == 'age':
                entries.sort(key=lambda x: x['age_seconds'], reverse=reverse)
            elif sort_by == 'size':
                entries.sort(key=lambda x: x['size_bytes'], reverse=reverse)
            
            return entries

    def force_evict(self, key):
        """Αναγκαστική αφαίρεση ενός entry."""
        with self.lock:
            if key in self.cache:
                self._remove_key(key)
                return True
            return False

    def preload(self, filenames):
        """
        Προφορτώνει μια λίστα από αρχεία στο cache.
        Χρήσιμο για warming up του cache.
        """
        loaded = []
        failed = []
        
        for filename in filenames:
            try:
                self.get_or_load(filename)
                loaded.append(filename)
            except Exception as e:
                failed.append((filename, str(e)))
        
        return {
            'loaded': loaded,
            'failed': failed,
            'stats': self.get_stats()
        }