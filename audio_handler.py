import pyaudio
import wave
import collections
import threading
import time
import os

class AudioRecorder:
    def __init__(self, save_folder="recordings"):
        self.CHUNK = 1024
        self.FORMAT = pyaudio.paInt16
        self.CHANNELS = 1
        self.RATE = 44100
        self.p = pyaudio.PyAudio()
        
        # 최근 1초(약 43개 청크)의 오디오를 항상 기억하는 버퍼 (앞글자 잘림 방지)
        self.pre_buffer_len = int(self.RATE / self.CHUNK * 1.0) 
        self.pre_buffer = collections.deque(maxlen=self.pre_buffer_len)
        
        self.frames = []
        self.is_recording = False
        self.start_time = 0
        
        if not os.path.exists(save_folder):
            os.makedirs(save_folder)
        self.save_folder = save_folder
        
        # 마이크 스트림 열기
        self.stream = self.p.open(format=self.FORMAT,
                                  channels=self.CHANNELS,
                                  rate=self.RATE,
                                  input=True,
                                  frames_per_buffer=self.CHUNK)

    def update(self):
        """메인 루프에서 계속 호출해줘야 함: 소리를 듣고 버퍼에 저장"""
        try:
            # exception_on_overflow=False: 비디오 처리가 느려도 오디오가 안 끊기게 함
            data = self.stream.read(self.CHUNK, exception_on_overflow=False)
            
            if self.is_recording:
                self.frames.append(data)
            else:
                # 녹음 중이 아닐 때는 pre_buffer에만 담아둠 (최근 1초 유지)
                self.pre_buffer.append(data)
                
        except Exception as e:
            print(f"Audio Error: {e}")

    def start_recording(self):
        if not self.is_recording:
            print(">>> [AUDIO] 녹음 시작")
            self.is_recording = True
            self.frames = list(self.pre_buffer) # 버퍼에 있던 내용(1초 전 소리)을 가져옴
            self.start_time = time.time()

    def stop_recording(self):
        if self.is_recording:
            print(">>> [AUDIO] 녹음 종료 및 저장")
            self.is_recording = False
            self._save_file()
            self.frames = [] # 초기화

    def _save_file(self):
        if len(self.frames) == 0: return

        filename = f"user_voice_{int(time.time())}.wav"
        filepath = os.path.join(self.save_folder, filename)
        
        wf = wave.open(filepath, 'wb')
        wf.setnchannels(self.CHANNELS)
        wf.setsampwidth(self.p.get_sample_size(self.FORMAT))
        wf.setframerate(self.RATE)
        wf.writeframes(b''.join(self.frames))
        wf.close()
        print(f">>> 파일 저장됨: {filepath}")

    def close(self):
        self.stream.stop_stream()
        self.stream.close()
        self.p.terminate()