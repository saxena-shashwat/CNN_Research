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
    def __init__(self, numfilters, ksize = 3, stride = 1, padding = "valid"):
        self.numfilters = numfilters
        self.ksize = ksize
        self.stride = stride
        self.padding = padding
        self.kernels = numpy.random.randn(numfilters, ksize, ksize) / (ksize * ksize) #scales initial weights to avoid exploding gradients
        self.biases = numpy.zeros(numfilters)

    def forward(self, input):
        self.lastin = input
        irow, icol = input.shape
        krow, kcol = self.ksize, self.ksize

        if self.padding == "same":
            outrow, outcol = irow, icol
            padrow, padcol = (krow - 1) // 2, (kcol - 1) // 2
        else:
            outrow, outcol = irow - krow + 1, icol - kcol + 1
            padrow, padcol = krow - 1, kcol - 1

        output = numpy.zeros((self.numfilters, outrow, outcol))

        for f in range(self.numfilters):
            fullconv = conv(input, self.kernels[f])
            output[f] = fullconv[padrow:padrow + outrow, padcol:padcol + outcol] + self.biases[f]

        return output

    def backward(self, dout, lr):
        irow, icol = self.lastin.shape
        krow, kcol = self.ksize, self.ksize
        yrow, ycol = irow + krow - 1, icol + kcol - 1

        if self.padding == "same":
            padrow, padcol = (krow - 1) // 2, (kcol - 1) // 2
        else:
            padrow, padcol = krow - 1, kcol - 1

        dkernels = numpy.zeros(self.kernels.shape)
        dbiases = numpy.zeros(self.biases.shape)
        inflip = self.lastin[::-1, ::-1] #flips input to compute kernel gradient via conv

        for f in range(self.numfilters):
            doutfull = numpy.zeros((yrow, ycol))
            doutfull[padrow:padrow + dout.shape[1], padcol:padcol + dout.shape[2]] = dout[f]

            grad = conv(doutfull, inflip)
            dkernels[f] = grad[irow - 1:irow - 1 + krow, icol - 1:icol - 1 + kcol]
            dbiases[f] = numpy.sum(dout[f])

        self.kernels -= lr * dkernels
        self.biases -= lr * dbiases
        return None

    """
    __init__() initialises the layer's parameters and random filter weights.
    self.kernels stores the filter weights for each feature map.
    self.stride determines how many pixels the kernel moves per step.
    self.padding determines how the image boundaries are handled.
    forward() accepts the input image and returns the convolved feature maps.
    backward() computes weight gradients using FFT convolution and updates the kernels.
    """

class layerT2:
    def __init__(self):
        self.lastin = None

    def forward(self, input):
        self.lastin = input
        return numpy.maximum(0, input) #sets all negative values to zero

    def backward(self, dout):
        din = dout.copy()
        din[self.lastin <= 0] = 0
        return din

    """
    __init__() prepares the activation layer cache.
    forward() applies the ReLU non-linearity to the feature maps.
    backward() passes gradients only where the input was positive.
    """

class layerT3:
    def __init__(self, psize = 2):
        self.psize = psize

    def forward(self, input):
        self.lastin = input
        numf, h, w = input.shape
        newh = h // self.psize
        neww = w // self.psize

        output = numpy.zeros((numf, newh, neww))

        for f in range(numf):
            for r in range(newh):
                for c in range(neww):
                    region = input[f, r * self.psize:(r + 1) * self.psize, c * self.psize:(c + 1) * self.psize]
                    output[f, r, c] = numpy.max(region)

        return output

    def backward(self, dout):
        din = numpy.zeros(self.lastin.shape)
        numf, newh, neww = dout.shape

        for f in range(numf):
            for r in range(newh):
                for c in range(neww):
                    region = self.lastin[f, r * self.psize:(r + 1) * self.psize, c * self.psize:(c + 1) * self.psize]
                    maxval = numpy.max(region)
                    mask = (region == maxval) #routes gradient only to the winning pixel
                    din[f, r * self.psize:(r + 1) * self.psize, c * self.psize:(c + 1) * self.psize] = mask * dout[f, r, c]

        return din

    """
    __init__() sets the pooling window size.
    forward() downsamples each feature map by taking the maximum in each window.
    backward() routes the incoming gradient back to the position of the maximum value.
    """

class layerT4:
    def __init__(self, inlen, nodes):
        self.weights = numpy.random.randn(inlen, nodes) / inlen
        self.biases = numpy.zeros(nodes)

    def forward(self, input):
        self.lastinshape = input.shape
        flat = input.flatten()
        self.lastin = flat

        totals = numpy.dot(flat, self.weights) + self.biases
        self.lasttotals = totals

        expvals = numpy.exp(totals - numpy.max(totals)) #subtracts max for numerical stability
        return expvals / numpy.sum(expvals, axis = 0)

    def backward(self, dout, lr):
        for i, grad in enumerate(dout):
            if grad == 0:
                continue

            texp = numpy.exp(self.lasttotals - numpy.max(self.lasttotals))
            s = numpy.sum(texp)

            doutdt = -texp[i] * texp / (s ** 2)
            doutdt[i] = texp[i] * (s - texp[i]) / (s ** 2)

            dldtotals = grad * doutdt
            dldw = self.lastin[:, numpy.newaxis] @ dldtotals[numpy.newaxis, :]
            dldb = dldtotals
            dldin = self.weights @ dldtotals

            self.weights -= lr * dldw
            self.biases -= lr * dldb

            return dldin.reshape(self.lastinshape)

    """
    __init__() initialises the fully connected weights and biases.
    forward() flattens the pooled maps and outputs class probabilities via softmax.
    backward() computes softmax and dense layer gradients, updates weights, and returns input gradients.
    """

def forwardPass(image, label, l1, l2, l3, l4):
    out = l1.forward((image / 255.0) - 0.5) #normalises pixel values to [-0.5, 0.5]
    out = l2.forward(out)
    out = l3.forward(out)
    out = l4.forward(out)

    loss = -numpy.log(out[label] + 1e-9)
    acc = 1 if numpy.argmax(out) == label else 0
    return out, loss, acc

def trainStep(image, label, l1, l2, l3, l4, lr = 0.005):
    out, loss, acc = forwardPass(image, label, l1, l2, l3, l4)

    grad = numpy.zeros(10)
    grad[label] = -1 / (out[label] + 1e-9) #initial cross-entropy loss gradient

    grad = l4.backward(grad, lr)
    grad = l3.backward(grad)
    grad = l2.backward(grad)
    l1.backward(grad, lr)

    return loss, acc

#loading training and testing datasets
dataDir = pl("./data/")
trainimages = readMNISTim(dataDir, "train-images.idx3-ubyte", ">IIII", numpy.uint8)
trainlabels = readMNISTlabel(dataDir, "train-labels.idx1-ubyte", ">II", numpy.uint8)
testimages = readMNISTim(dataDir, "t10k-images.idx3-ubyte", ">IIII", numpy.uint8)
testlabels = readMNISTlabel(dataDir, "t10k-labels.idx1-ubyte", ">II", numpy.uint8)

#initialising the CNN layers: 28x28 -> 26x26x8 -> 13x13x8 -> 10
convLayer = layerT1(numfilters = 8, ksize = 3, padding = "valid")
reluLayer = layerT2()
poolLayer = layerT3(psize = 2)
softLayer = layerT4(13 * 13 * 8, 10)

epochs = 3
lr = 0.005
numtrain = 2000 #increase up to 60000 for full training

print("\n--- Starting Training ---")
for epoch in range(epochs):
    print("\nEpoch: ", epoch + 1)

    perm = numpy.random.permutation(numtrain) #shuffles the training data each epoch
    timages = trainimages[perm]
    tlabels = trainlabels[perm]

    loss = 0
    correct = 0

    for i, (im, label) in enumerate(zip(timages, tlabels)):
        if i % 200 == 199:
            print("Step:", i + 1, "| Avg Loss:", round(loss / 200, 4), "| Accuracy:", round((correct / 200) * 100, 2), "%")
            loss = 0
            correct = 0

        l, acc = trainStep(im, label, convLayer, reluLayer, poolLayer, softLayer, lr)
        loss += l
        correct += acc

print("\n--- Testing Model ---")
testloss = 0
testcorrect = 0
numtest = 500 #increase up to 10000 for full test set

for im, label in zip(testimages[:numtest], testlabels[:numtest]):
    _, l, acc = forwardPass(im, label, convLayer, reluLayer, poolLayer, softLayer)
    testloss += l
    testcorrect += acc

print("Test Loss:", round(testloss / numtest, 4))
print("Test Accuracy:", round((testcorrect / numtest) * 100, 2), "%")

#visualising a single test prediction
sampleidx = 0
probs, _, _ = forwardPass(testimages[sampleidx], testlabels[sampleidx], convLayer, reluLayer, poolLayer, softLayer)
pred = numpy.argmax(probs)

pyplot.imshow(testimages[sampleidx], cmap = "gray")
pyplot.title(f"Actual: {testlabels[sampleidx]} | Predicted: {pred}")
pyplot.axis("off")
pyplot.show()