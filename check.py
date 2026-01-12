import os

print(len(os.listdir("dataset/train/rgb")))
print(len(os.listdir("dataset/train/thermal")))
print(len(os.listdir("dataset/test/rgb")))
print(len(os.listdir("dataset/test/thermal")))