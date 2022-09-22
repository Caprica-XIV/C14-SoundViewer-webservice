import ctypes
import math
from sys import exc_info
from threading import Thread
from time import sleep
import time
import sounddevice as sd
import numpy
import librosa

class SoundCapture:
    def __init__(self) -> None:
        """ Constructeur """
        self.audio = None
        self.stream = None
        self.chunk = 1024
        self.channels = 2
        self.fps = 1
        self.rate = 44100
        self.signals = []
        self.getout = False
        self.thread = None
        self.min = 999
        self.max = 0
        self.spectrum_max = .0
        self.spectrum_min = .0
        self.spectrum_mode = False
        self.last_time = time.time()
        ctypes.windll.ole32.CoInitialize(None)
        
    def getDevices(self):
        """Retourne les inputs disponibles

        Returns:
            Tuple[] (nom, device index, sample rate)
        """
        ans = []
        for api in sd.query_hostapis():
            for d in api["devices"]:
                info = sd.query_devices(d)
                if info["max_input_channels"] > 0:
                    ans.append((api["name"] + " - " + info["name"], info["index"], info["default_samplerate"]))
                    
        return ans
        
    def setDevice(self, id) -> bool:
        """
        Définit le device à utiliser
        
        Args:
            id (int): index de device
        Returns:
            bool: succès ou échec
        """
        try:
            self.stop_capture()
            info = sd.query_devices(device=id)
            print(f'setDevice id={id} info={info}')
            sd.default.device = id
            ctypes.windll.ole32.CoInitialize(None)
            self.channels = int(info["max_input_channels"])
            self.rate = int(info["default_samplerate"])
        except Exception as e:
            print(f'Exception setDevice', exc_info=e)
            return False
        return True
            
    def setSpectrumMode(self, mode) -> bool:
        """
        Définit le mode spectrogramme ou wave

        Args:
            mode (bool): True pour activer le mode spectrogramme
        Returns:
            bool: True succès
        """
        if type(mode) is bool:
            self.spectrum_mode = mode
            return True
        else:
            return False
    
    def stop_capture(self) -> None:
        """ Arrête la capture """
        self.getout = True
        sd.stop()
        
    def start_capture(self) -> None:
        """ Démarre la capture du périphérique sélectionné """
        if self.thread and self.thread.is_alive():
            self.stop_capture()
            sleep(0.3)
            
        self.thread = Thread(target=self.worker, name='C14 sound capture')
        self.thread.daemon = True
        self.thread.start()
        
    def worker(self) -> None:
        """ Démarrage de la capture """
        self.getout = False
        print(f'Ouverture du stream')
        sleep(3)
        sd.stop()
        ctypes.windll.ole32.CoInitialize(None)
        cpt = 0
        while not self.getout:
            # Timeout
            if time.time() > self.last_time + 10:
                self.getout = True
                
            try:
                raw = sd.rec(frames=int(self.rate/self.fps),
                             samplerate=self.rate,
                             channels=self.channels,
                             dtype='float32')
                sd.sleep(int(1000 / self.fps))
                
                if self.spectrum_mode:
                    self.spectrum(raw)
                else:
                    self.callback(raw, None, None, None)
                
            except Exception as e:
                print(f'Exception durant open stream', exc_info=e)
                self.getout = True
        sd.stop()
        print("--- End of worker")
        
        
    def spectrum(self, outdata):
        """
        Calcul du spectrogramme du signal
        """
        try:
            # for val in outdata:
            if self.channels > 1: # and len(val) > 1:
                data = outdata[:, 0]
            else:
                data = outdata
                
            self.signals = []
            
            # Mel scale via librosa
            mel_signal = librosa.feature.melspectrogram(y=data, sr=self.rate) #, hop_length=int(self.rate/300), n_fft=2048)
            S_db = librosa.power_to_db(numpy.abs(mel_signal), ref=numpy.max) # 128 fréquences x 87 mesures en dB
            # self.spectrum_max = .0
            # self.spectrum_min = .0
            for f in S_db:
                for db in f:
                    val = db
                    if math.isnan(val):
                        val = self.spectrum_min
                    if math.isinf(val):
                        val = 0
                    if numpy.greater(self.spectrum_min, val):
                        self.spectrum_min = val
                    if numpy.greater(val,self.spectrum_max):
                        self.spectrum_max = val
                        
            # on ramène sur une échelle de couleur 0-255
            # 255 => 0dB et 0 => -80dB (engin spectrum_min)
            colours = []
            for f in S_db:
                toto = []
                for db in f:
                    if self.spectrum_min != 0:
                        tmp = numpy.divide(-255.0, self.spectrum_max - self.spectrum_min)
                        tmp = numpy.multiply(db - self.spectrum_min, tmp)
                        tmp = numpy.add(tmp, 255.0)
                    else:
                        tmp = 0
                    toto.append(int(numpy.ceil(tmp)))
                colours.append(toto)
            
            for v in colours:
                self.signals.append(v)
                
        except Exception as e:
            print("Erreur dans le calcul du spectrogram", exc_info = e)

                    
    def callback(self, outdata, frames, time, status):
        """ 
        Callback du stream 
        """
        try:
            data = []
            for val in outdata:
                if self.channels > 1 and len(val) > 1:
                    data.append(numpy.divide(numpy.add(val[0], val[1]), 2))
                else:
                    data.append(val[0])
                                
            # il faut rationaliser les datas selon min/max pour envoyer des int rationnel
            max = numpy.max(data)
            min = numpy.min(data)
            
            if max > self.max:
                self.max = max
            if min < self.min:
                self.min = min
            range = numpy.subtract(self.max, self.min)
            # print(f'{sorted[-1]} - {sorted[0]} = {range}')
            self.signals = []
            for val in data:
                if not numpy.equal(range, 0):
                    # tmp = numpy.float_(val - self.min) / numpy.float_(range)
                    try:
                        tmp = numpy.subtract(val, self.min)
                        tmp = numpy.divide(tmp, range)
                        tmp = numpy.multiply(200, tmp)
                        tmp = numpy.subtract(tmp, 100)
                        intValue = int(numpy.int_(tmp))
                        if intValue > 100:
                            intValue = 100
                        if intValue < -100:
                            intValue = -100

                        # print(f'{self.min} < {val} < {self.max} : {range} => {tmp} -> {intValue}')
                        self.signals.append(intValue)
                    except Exception as e:
                        self.signals.append(0)    
                    
                else:
                    self.signals.append(0)
        except Exception as e:
            print("Erreur dans callback", exc_info = e)

# print(sd.query_hostapis())
# for api in sd.query_hostapis():
#     # if "WASAPI" in api["name"]:
#         # print(api["default_input_device"])
#         for d in api["devices"]:
#             info = sd.query_devices(d)
#             if info["max_input_channels"] > 0:
#                 print(f'{api["name"]} {info}')
#                 print(' ')

# sc = SoundCapture()
# sc.setDevice(12)
# sc.setSpectrumMode(True)
# sc.start_capture()
# sleep(10)
# sc.stop_capture()