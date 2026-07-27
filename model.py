import tensorflow as tf
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, BatchNormalization,
    Flatten, Dense, Concatenate, Reshape
)
from tensorflow.keras.models import Model

from config import INSTRUMENTS


def build_submodel(x, instrument_name):
    """
    Build one submodel (independent processing path) for a single instrument.
    Takes the shared MFCC input and returns a single output neuron
    (probability that this instrument is present).
    """
    x = Conv2D(128, (3, 3), activation='relu', padding='same',
               name=f'{instrument_name}_conv1')(x)
    x = MaxPooling2D((2, 2), name=f'{instrument_name}_pool1')(x)
    x = BatchNormalization(name=f'{instrument_name}_bn1')(x)

    x = Conv2D(64, (3, 3), activation='relu', padding='same',
               name=f'{instrument_name}_conv2')(x)
    x = MaxPooling2D((2, 2), name=f'{instrument_name}_pool2')(x)
    x = BatchNormalization(name=f'{instrument_name}_bn2')(x)

    x = Conv2D(32, (3, 3), activation='relu', padding='same',
               name=f'{instrument_name}_conv3')(x)
    x = MaxPooling2D((2, 2), name=f'{instrument_name}_pool3')(x)
    x = BatchNormalization(name=f'{instrument_name}_bn3')(x)

    x = Flatten(name=f'{instrument_name}_flatten')(x)

    x = Dense(64, activation='relu', name=f'{instrument_name}_dense1')(x)
    x = Dense(32, activation='relu', name=f'{instrument_name}_dense2')(x)
    x = Dense(16, activation='relu', name=f'{instrument_name}_dense3')(x)
    output = Dense(1, activation='sigmoid', name=f'{instrument_name}_output')(x)

    return output


def build_model(input_shape):
    """
    Build the full model: shared input -> N independent submodels -> concatenated output.
    input_shape: (n_mfcc, time_frames, 1)  e.g. (40, 259, 1)
    """
    mfcc_input = Input(shape=input_shape, name='mfcc_input')

    submodel_outputs = []
    for instrument in INSTRUMENTS:
        output = build_submodel(mfcc_input, instrument)
        submodel_outputs.append(output)

    final_output = Concatenate(name='final_output')(submodel_outputs)

    model = Model(inputs=mfcc_input, outputs=final_output, name='instrument_detector')
    return model


if __name__ == "__main__":
    # Quick sanity check: build the model and print its summary
    model = build_model(input_shape=(40, 259, 1))
    model.summary()