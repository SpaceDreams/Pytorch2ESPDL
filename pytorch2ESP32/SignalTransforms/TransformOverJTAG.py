import struct
import time
import numpy as np
import serial

import torch
import torch.nn as nn

PORT = "COM7"  # Replace with your port
ackFLAG = 0x06
# Choose a chunk size that is a multiple of 4 bytes (e.g., 1024 bytes = 256 floats)
def GET_transformXsize(framesamples):
    FRAME_LENGTH = 20 #ms
    FRAME_SHIFT = 10 #ms
    return (((framesamples)-(FRAME_LENGTH))//(FRAME_SHIFT)+1)

def write_chunk_to_esp32(ser,chunk,initalize):
    # 1. Pack header: 1-byte length initialization flag
    init = 0x00
    if initalize: init = 0x01
    # 2. Pack header: 3-byte length
    #print(f"Chunk size: {len(chunk)} bytes")
    header = struct.pack("<BH", init, len(chunk))
    # 2. Send header + chunk payload
    ser.write(header)
    ser.flush()
    ack = ser.read(1)
    if not ack or ack[0] != ackFLAG:
        print(f"Warning: Failed to receive ACK ${ack}")
        return
    #print(f"Acknowledge: ${ack}")
    ser.write(chunk)
    ser.flush()
    #print("Wrote One Chunk")

def read_response_from_esp32(ser):
    # 1. Read the 2-byte length header sent from the ESP32
    header = ser.read(2)
    if len(header) < 2:
        print("Timeout or missing response header from ESP32.")
        return None
    # Unpack as a 2-byte unsigned integer (little-endian '<I')
    response_len = struct.unpack("<H", header)[0]
    #print(f"Will recieve {response_len} bytes")
    pyack=struct.pack("<B",ackFLAG)
    ser.write(pyack)
    ser.flush()
    # 2. Read the exact number of payload bytes
    payload_data = ser.read(response_len)
    if len(payload_data) < response_len:
        print(f"Incomplete response payload received: {len(payload_data)} bytes")
        unpacked_bytes, = struct.unpack(f'{len(payload_data)}s', payload_data)
        print(unpacked_bytes.decode('utf-8'))
        return None
    # 3. Convert bytes directly into a NumPy float32 array
    result_array = np.frombuffer(payload_data, dtype=np.float32)

    # 4. Final Acknowledgement:
    payload_data = ser.read(27)
    unpacked_bytes, = struct.unpack(f'{len(payload_data)}s', payload_data)
    #print(unpacked_bytes.decode('utf-8'))
    return result_array

def stream_floats_to_esp32(np_array: np.ndarray):
    # Ensure the array is float32
    float_array = np_array.astype(np.float32)
    raw_data = float_array.tobytes()
    chunk_byte_size=48000 # = WindowStride*4

    #print(
    #    f"Streaming {len(float_array)} floats ({len(raw_data)} bytes) to"
    #    " ESP32-S3..."
    #)
    dum = []
    with serial.Serial(PORT,timeout=10.0) as ser:
        ser.reset_input_buffer()
        ser.reset_output_buffer()
        total_len = len(raw_data)
        for i in range(0, total_len, chunk_byte_size):
            # 1 Write data
            write_chunk_to_esp32(ser,raw_data[i : i + chunk_byte_size],i==0)
            # 2. Wait for ACK from ESP32-S3
            ack = ser.read(1)
            if not ack or ack[0] != 0x06:
                print(f"Warning: Failed to receive ACK at byte offset {i}.")
                break
            #else: print(f"Acknowledge: ${ack}")
            # 3. Read results and append to buffer
            #time.sleep(1.0)
            buf = read_response_from_esp32(ser)
            if buf is None:
                return print("Error on reading from ESP32")
            dum.append(buf)
        ser.reset_input_buffer()
        ser.reset_output_buffer()
    time.sleep(2.0)
    #print("Float stream complete!")

    return np.concatenate(dum).reshape(GET_transformXsize(1000),40)

class ESP32s3Transform(nn.Module):
    def __init__(self, sample_frequency=48000.0, frame_length=25.0, frame_shift=10.0):
        super().__init__()
        self.sample_frequency = sample_frequency
        self.frame_length = frame_length
        self.frame_shift = frame_shift

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        res= stream_floats_to_esp32(
            waveform
        )
        return torch.from_numpy(res)

# Example usage with dummy float data (e.g., 1 second of audio features)
if __name__ == "__main__":
  dummy_floats = np.random.randn(4000).astype(np.float32)
  stream_floats_to_esp32(dummy_floats)