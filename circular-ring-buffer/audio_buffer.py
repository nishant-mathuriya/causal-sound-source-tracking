BUFFER_SIZE = 48000 # turns out to be around 2s for an audio with sampling rate 24k Hz.
ARRAY_SIZE = 4

import soundfile as sf
import numpy as np

#Then we need to find a way to get an input, like continuously.
#For now, using numpy array for buffer, can later experiment with linked lists also.

class Buffer:
    def __init__(self, size, array):
        self.size = size
        self.buffer = np.zeros((array, size))
        self.read_ptr = 0
        self.write_ptr = 0
        self.full = 0

    def enqueue(self, sample):
        if self.full: raise OverflowError("Buffer is full.")
        for i in range(len(sample)):
            self.buffer[i][self.write_ptr] = sample[i]
        self.write_ptr = (self.write_ptr+1)%self.size
        if self.write_ptr == self.read_ptr: self.full = 1

    def dequeue(self):
        if self.read_ptr != self.write_ptr or self.full == 1:
            sample = self.buffer.T[self.read_ptr]
            self.read_ptr = (self.read_ptr + 1)%self.size
            self.full = 0
        else:
            raise ValueError
        return sample

def shaper(data):
    #shapes and validates the data to be processed.
    if data.ndim != 2 or data.shape[1] != ARRAY_SIZE:
        raise ValueError("Expected audio block with shape (samples, ARRAY_SIZE).")
    return data.T

def receiver_file(file,buffer):
    #chunks the data and adds to buffer.
    with sf.SoundFile(file) as f:
        sr = f.samplerate
        for block in f.blocks(blocksize = 0.01 * sr):
            buffer.enqueue(shaper(block))
