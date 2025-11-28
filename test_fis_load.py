import matlab.engine
import matlab
import os

print("Starting MATLAB...")
eng = matlab.engine.start_matlab()
print("MATLAB started!")

base_dir = os.path.dirname(os.path.abspath(__file__))
fis_path = os.path.join(base_dir, "student_performance_anfis.fis")

print("FIS path:", fis_path)
print("Exists:", os.path.exists(fis_path))

# Step 1: load the .fis
legacy_fis = eng.readfis(fis_path, nargout=1)
print("Loaded legacy FIS")

# Step 2: convert old-format FIS ➜ new object (mamfis/sugfis)
fis = eng.convertfis(legacy_fis, nargout=1)
print("Converted FIS")

# Step 3: evaluate with a test input
x = matlab.double([[50, 60, 70]])  # 3 inputs
output = eng.evalfis(fis, x, nargout=1)
print("Model output:", output)



