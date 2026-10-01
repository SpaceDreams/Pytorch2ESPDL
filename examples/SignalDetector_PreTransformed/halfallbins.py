import numpy as np
filename={'fauceton','faucetoff'}
for item in filename:
	# 1. Read the binary file (specify your correct dtype, e.g., np.uint8, np.float32)
	data = np.fromfile(f"training/{item}.bin", dtype=np.float32).reshape((-1,99,40))
	
	# 2. Split the array in half
	midpoint = data.shape[0] // 2
	first_half = data[:midpoint,:,:]
	second_half = data[midpoint:,:,:]  # Keeps the other (second) half
	
	# 3. Save the other half to a new binary file
	with open(f"testing/{item}.bin", "wb") as f_test:
		f_test.write(first_half.tobytes())  # .tobytes() exports pure raw data safely
	with open(f"training/{item}.bin", "wb") as f_train:
		f_train.write(second_half.tobytes())