import os
from config import DATA_DIR, PLOTS_DIR, IMAGES_DIR
import wfdb
import matplotlib.pyplot as plt
import numpy as np

class Record:
    def __init__(self, dataset, record_id, duration_seconds=10, hea_type=1):
        """
        Initializes the Record object by reading metadata.

        Parameters:
        - dataset (str): The dataset to which the record belongs.
        - record_id (str): The ID of the record to read (e.g., '14046').
        - duration_seconds (int): The duration of the data to read in seconds (default is 10 seconds).
        - hea_type (int): The type of the header file (default is 1).
        """
        self.dataset = dataset
        self.record_id = str(record_id)
        self.header_path = os.path.join(DATA_DIR, self.dataset, self.record_id + ".hea")
        self.path = os.path.join(DATA_DIR, self.dataset, self.record_id)
        
        self.num_signals = 0
        self.signals = []
        self.sampling_rate = 0
        self.real_num_samples = 0
        self.real_duration_seconds = 0.0
        self.age = "Inconnu"
        self.sex = "Inconnu"
        
        self.num_samples = 0
        self.duration_seconds = 0.0
        
        self.record = None
        self.annotation = None
        
        # Parse the header file to populate the attributes
        if hea_type == 1:
            self._parse_hea_file()
        elif hea_type == 2:
            self._parse_hea_file_2()
        
        # Set the duration
        self.set_duration(duration_seconds=duration_seconds)
        
    def _parse_hea_file(self):
        """
        Parses the .hea file to extract metadata about the record for type 1.
        Handles multi-word signal names (e.g., "ECG I filtered") gracefully.
        """
        try:
            with open(self.header_path, 'r') as f:
                lines = f.readlines()
        
        except FileNotFoundError:
            print(f"❌ Header file not found for record {self.record_id}")
            return
        
        if not lines or len(lines) == 0:
            raise ValueError(f"❌ Header file is empty for record {self.record_id}")

        # 1st line : num_signals, sampling_rate, real_num_samples
        first_line = lines[0].strip().split()
        if len(first_line) < 4:
            raise ValueError(f"❌ Header file's first line is malformed for record {self.record_id}: {lines[0]}")
        
        self.num_signals = int(first_line[1])
        self.sampling_rate = int(first_line[2])
        self.real_num_samples = int(first_line[3])
        
        self.real_duration_seconds = self.real_num_samples / self.sampling_rate
        
        # Parse remaining lines safely by stripping whitespaces first
        for line in lines[1:]:
            line = line.strip()
            if not line:
                continue
            
            # If the line starts with "#", it contains age and sex metadata
            if line.startswith("#"):
                if "Age:" in line:
                    self.age = line.split("Age:")[1].split()[0]
                if "Sex:" in line:
                    self.sex = line.split("Sex:")[1].split()[0]

            # Otherwise, it should contain signal information
            else:
                parts = line.split()
                if len(parts) >= 9:
                    try:
                        # Reconstruct multi-word signal names like "ECG I filtered"
                        signal_name = " ".join(parts[8:])
                        
                        # Handle potential calibration/gain layout inconsistencies safely
                        gain_str = parts[2]
                        baseline = 0
                        if "(" in gain_str:
                            if "/" in gain_str:
                                gain_str = gain_str.split("/")[0]
                            _, base_val = gain_str.replace(")", "").split("(")
                            baseline = int(base_val)
                        else:
                            try:
                                baseline = int(gain_str)
                            except ValueError:
                                baseline = 0

                        self.signals.append({
                            "name": signal_name,
                            "format_code": int(parts[1]),
                            "baseline": baseline,
                            "adc_resolution": int(parts[3]),
                            "adc_zero_value": int(parts[4]),
                            "first_sample_value": int(parts[5]),
                            "checksum": int(parts[6]),
                            "block_size": int(parts[7])
                        })
                    except (IndexError, ValueError) as e:
                        print(f"⚠️ Warning: Signal line is malformed: {line} | Error: {e}")

    def _parse_hea_file_2(self):
        """
        Parses the .hea file to extract metadata about the record for type 2.
        """
        try:
            with open(self.header_path, 'r') as f:
                lines = f.readlines()
        
        except FileNotFoundError:
            print(f"❌ Header file not found for record {self.record_id}")
            return
        
        if not lines or len(lines) == 0:
            raise ValueError(f"❌ Header file is empty for record {self.record_id}")

        first_line = lines[0].strip().split()
        if len(first_line) < 4:
            raise ValueError(f"❌ Header file's first line is malformed for record {self.record_id}: {lines[0]}")
        
        self.record_name = first_line[0] 
        self.num_signals = int(first_line[1])
        self.sampling_rate = float(first_line[2])
        self.real_num_samples = int(first_line[3])
        
        self.real_duration_seconds = self.real_num_samples / self.sampling_rate
        
        for line in lines[1:]:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                if "Age:" in line:
                    self.age = line.split("Age:")[1].split()[0]
                if "Sex:" in line:
                    self.sex = line.split("Sex:")[1].split()[0]
                continue
            
            parts = line.split()
            if len(parts) >= 9:
                try:
                    gain_str = parts[2]
                    gain = 1000.0
                    baseline = 0
                    units = "mV"
                    
                    if "/" in gain_str:
                        gain_base_part, units = gain_str.split("/")
                    else:
                        gain_base_part = gain_str
                        
                    if "(" in gain_base_part:
                        gain_val, base_val = gain_base_part.replace(")", "").split("(")
                        gain = float(gain_val)
                        baseline = int(base_val)
                    else:
                        gain = float(gain_base_part)

                    self.signals.append({
                        "filename": parts[0],
                        "format_code": int(parts[1]),
                        "adc_gain": gain,
                        "baseline": baseline,
                        "units": units,
                        "adc_resolution": int(parts[3]),
                        "adc_zero_value": int(parts[4]),
                        "first_sample_value": int(parts[5]),
                        "checksum": int(parts[6]),
                        "block_size": int(parts[7]),
                        "name": " ".join(parts[8:])
                    })
                except (IndexError, ValueError) as e:
                    print(f"⚠️ Warning: Signal line is malformed: {line} | Error: {e}")

    def set_duration(self, duration_seconds=10):
        """
        Sets the duration of the data to read in seconds.
        """
        if duration_seconds <= 0:
            raise ValueError(f"❌ Duration must be a positive integer. Received: {duration_seconds}")
        
        self.duration_seconds = min(float(duration_seconds), float(self.real_duration_seconds))
        self.num_samples = int(self.duration_seconds * self.sampling_rate)
        
        try:
            self.record = wfdb.rdrecord(self.path, sampfrom=0, sampto=self.num_samples)
            self.annotation = None
            try:
                self.annotation = wfdb.rdann(self.path, 'atr', sampfrom=0, sampto=self.num_samples-1)
            except Exception as e:
                print(f"⚠️ Warning: No annotation file found for record {self.record_id}. Continuing without annotations.")
            
            for i in range(self.num_signals):
                self.signals[i]['data'] = self.record.p_signal[:, i] if self.record.p_signal is not None else []
        
        except FileNotFoundError:
            print(f"❌ Data file not found for record {self.record_id}. Cannot read data.")
    
    def plot(self):
        """
        Plots the ECG data for this record.
        """
        if not self.duration_seconds:
            print(f"❌ Duration is not set for record {self.record_id}. Cannot plot.")
            return
        
        if not self.record:
            print(f"❌ No data available for record {self.record_id}. Cannot plot.")
            return
        
        try:
            fig = wfdb.plot_wfdb(
                record=self.record,
                annotation=self.annotation,
                title=f"Record {self.record_id} (First {self.duration_seconds} seconds)",
                time_units='seconds',
                figsize=(12, 6),
                return_fig=True
            )

            os.makedirs(PLOTS_DIR, exist_ok=True)
            fig_path = os.path.join(PLOTS_DIR, f"{self.record_id.replace('/', '_')}_{int(self.duration_seconds)}s_plot.png")
            fig.savefig(fig_path)
            print(f"✅ Plot saved to {fig_path}")
            plt.show()
            
        except FileNotFoundError:
            print(f"❌ Data file not found for record {self.record_id}. Cannot plot.")
    
    def convert_to_image(self, adapt_line_size=False, show_after=False, show_unregular_notes=False):
        """
        Converts the ECG signals to images and saves it to the images directory.
        """
        if not self.duration_seconds or not self.record:
            print(f"❌ Missing data configuration parameters. Cannot convert to image.")
            return
        
        if not self.annotation or self.annotation.sample is None:
            print(f"⚠️ Warning: No annotations available for pulse positioning parameters.")
            return
        
        for signal in self.signals:
            signal_name = signal['name']
            signal_data = signal.get('data', [])
            
            if len(signal_data) == 0:
                continue
            
            min_val = min(signal_data)
            max_val = max(signal_data)
            
            if max_val - min_val == 0:
                continue
            
            normalized_data = [(value - min_val) / (max_val - min_val) * 255 for value in signal_data]
            
            peak_locations = self.annotation.sample
            num_peaks = len(peak_locations)
            max_line_length = max([peak_locations[i+1] - peak_locations[i] for i in range(num_peaks - 1)]) if num_peaks > 1 else len(normalized_data)

            height = num_peaks
            width = max_line_length
            image_array = [[0 for _ in range(width)] for _ in range(height)]
            
            for i in range(num_peaks - 1):
                start = peak_locations[i]
                end = peak_locations[i + 1]
                line_data = normalized_data[start:end]
                if adapt_line_size:
                    line_data = [line_data[int(j * len(line_data) / width)] for j in range(width)]
                
                if show_unregular_notes and self.annotation.symbol is not None:
                    if self.annotation.symbol[i] == 'V':
                        line_data = [255 if value > 0 else 0 for value in line_data]
                    elif self.annotation.symbol[i] == 'A':
                        line_data = [128 if value > 0 else 0 for value in line_data]
                    elif self.annotation.symbol[i] == '+':
                        line_data = [200 if value > 0 else 0 for value in line_data]
                    elif self.annotation.symbol[i] != 'R':
                        line_data = [100 if value > 0 else 0 for value in line_data]
                
                for j in range(min(len(line_data), width)):
                    image_array[i][j] = int(line_data[j])
            
            os.makedirs(IMAGES_DIR, exist_ok=True)
            safe_record_id = self.record_id.replace('/', '_')
            image_path = os.path.join(IMAGES_DIR, f"{safe_record_id}_{signal_name.replace(' ', '_')}_{self.duration_seconds}_image.png")
            plt.imsave(image_path, image_array, cmap='gray', vmin=0, vmax=255)
            if show_after:
                plt.imshow(image_array, cmap='gray', vmin=0, vmax=255)
                plt.axis('off')
                plt.show()
            print(f"✅ Image saved to {image_path}")
    
    def print_annotations(self):
        """
        Prints the annotations for the loaded duration.
        """
        if not self.annotation or self.annotation.sample is None:
            print(f"❌ No annotations available for record {self.record_id}.")
            return
        
        samples = self.annotation.sample
        symbols = self.annotation.symbol
        aux_notes = self.annotation.aux_note if self.annotation.aux_note is not None else [""] * len(samples)
        
        print(f"\n📊 --- ANNOTATIONS FOR RECORD {self.record_id} (0 to {self.duration_seconds}s) ---")
        for i in range(len(samples)):
            sample_idx = samples[i]
            time_sec = sample_idx / self.sampling_rate
            symbol = symbols[i]
            note = aux_notes[i].strip() if i < len(aux_notes) and aux_notes[i] else ""
            print(f"{time_sec:<12.3f} | {sample_idx:<10d} | {symbol:<8} | {note}")

    def center_in_zero(self):
        """
        Centers the signal data around zero.
        """
        if not self.record or self.record.p_signal is None:
            return
        
        for i in range(self.num_signals):
            signal_data = self.record.p_signal[:, i]
            mean_value = sum(signal_data) / len(signal_data)
            self.signals[i]['data'] = [value - mean_value for value in signal_data]
            
        self.record.p_signal = self.record.p_signal - self.record.p_signal.mean(axis=0)
    
    def align_with_annotation(self, index_of_annotation_to_align=2):
        """
        Aligns the signal data with the specified annotation boundary element.
        """
        if not self.annotation or self.annotation.sample is None:
            return
        
        if index_of_annotation_to_align >= len(self.annotation.sample):
            return
        
        align_sample = self.annotation.sample[index_of_annotation_to_align]
        
        for i in range(self.num_signals):
            signal_data = self.signals[i].get('data', [])
            if len(signal_data) > 0:
                self.signals[i]['data'] = signal_data[align_sample:]
            
        if self.record.p_signal is not None:
            self.record.p_signal = self.record.p_signal[align_sample:]
            self.num_samples = len(self.record.p_signal)
            self.duration_seconds = self.num_samples / self.sampling_rate
        
        self.annotation.sample = self.annotation.sample - align_sample
        valid_indices = self.annotation.sample >= 0
        self.annotation.sample = self.annotation.sample[valid_indices]
        
        if self.annotation.symbol is not None:
            self.annotation.symbol = np.array(self.annotation.symbol)[valid_indices].tolist()
        if self.annotation.chan is not None:
            self.annotation.chan = self.annotation.chan[valid_indices]
        if self.annotation.aux_note is not None:
            self.annotation.aux_note = np.array(self.annotation.aux_note)[valid_indices].tolist()
        
    def __str__(self):
        hours = int(self.real_duration_seconds // 3600)
        minutes = int((self.real_duration_seconds % 3600) // 60)
        signal_info = "\n".join([f"    - {sig['name']} (Format {sig['format_code']})" for sig in self.signals])
        return f"Record: {self.record_id} | Sampling Rate: {self.sampling_rate}Hz | Duration: {hours}h {minutes}m\nSignals:\n{signal_info}"

if __name__ == "__main__":
    record = Record("ecgiddb", "Person_01/rec_1", duration_seconds=10)
    record.plot()