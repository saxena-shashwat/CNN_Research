import numpy
from matplotlib import pyplot
import struct
from pathlib import Path as pl

def readMNISTim(dataDir, fname, bits, fdtype):
    with open(dataDir / fname, "rb") as f:
        header = f.read(16) #skips the header

        magic, count, rows, cols = struct.unpack(bits, header)
        print("Header Information: \nMagic Number: ", magic, "\nCount: ", count,"\nRows: ", rows,"\nColumns: ", cols)
        images = numpy.frombuffer(f.read(), dtype = fdtype)

    return (images.reshape(count, rows, cols))

def readMNISTlabel(dataDir, fname, bits, fdtype):
    with open(dataDir / fname, "rb") as f:
        header = f.read(8)

        magic, count = struct.unpack(bits, header)

        labels = numpy.frombuffer(f.read(), dtype = fdtype)

        return (labels)

def conv(i, k):
    irow, icol = i.shape
    krow, kcol = k.shape

    yrow = irow + krow - 1
    ycol = icol + kcol - 1
    yshape = (yrow, ycol)

    Iw = numpy.fft.fft2(i, s=yshape) #the s argument gives numpy the shape of the output matrix
    Kw = numpy.fft.fft2(k, s=yshape) #helping numpy automatically zero pad the matrices

    Yw = Iw * Kw
    y = numpy.fft.ifft2(Yw)
    return numpy.real(y)

class layerT1:
    def __init__(self, kernel, stride = 1, padding="same"):
        self.kernel = kernel
        self.stride = stride
        self.padding = padding

    def forward(self, input):
        y = conv(input, self.kernel)
        return y

    """
    __init__() initialises the layer's parameters.
    self.kernel stores the filter weights.
    self.stride determines how many pixels the kernel moves per step.
    self.padding determines how the image boundaries are handled.
    forward() accepts the input and returns the transformed feature map.
    """


trainimages = readMNISTim(pl("./data/"), "train-images.idx3-ubyte", ">IIII", numpy.uint8)
trainlabels = readMNISTlabel(pl("./data/"), "train-labels.idx1-ubyte", ">II", numpy.uint8)

