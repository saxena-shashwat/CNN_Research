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



trainimages = readMNISTim(pl("./data/"), "train-images.idx3-ubyte", ">IIII", numpy.uint8)
trainlabels = readMNISTlabel(pl("./data/"), "train-labels.idx1-ubyte", ">II", numpy.uint8)

kEdgeDetection = numpy.array([
    [-1, -1, -1],
    [-1,  8, -1],
    [-1, -1, -1]
])

l1test = conv(trainimages[0], kEdgeDetection)

pyplot.imshow(l1test, cmap="gray")
pyplot.axis("off")
pyplot.show()