import tensorflow as tf
from tensorflow.keras import layers, Model

class ZeroDCE(Model):
    def __init__(self):
        super(ZeroDCE, self).__init__()
        self.conv1 = layers.Conv2D(32, (3,3), activation='relu', padding='same')
        self.conv2 = layers.Conv2D(32, (3,3), activation='relu', padding='same')
        self.conv3 = layers.Conv2D(32, (3,3), activation='relu', padding='same')
        self.conv4 = layers.Conv2D(32, (3,3), activation='relu', padding='same')
        self.conv5 = layers.Conv2D(24, (3,3), activation='relu', padding='same')
        self.conv6 = layers.Conv2D(8, (3,3), activation='relu', padding='same')
        self.conv7 = layers.Conv2D(3, (3,3), activation='tanh', padding='same')

    def call(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        x3 = self.conv3(x2)
        x4 = self.conv4(x3)
        x5 = self.conv5(x4)
        x6 = self.conv6(x5)
        out = self.conv7(x6)
        return out
