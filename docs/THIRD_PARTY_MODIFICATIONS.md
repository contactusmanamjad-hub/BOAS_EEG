# Third-Party Modifications

## TinySleepNet

- Adapted to six-channel, 128 Hz EEG input.
- Implemented within the common PyTorch benchmark protocol.
- Used harmonized five-class sleep-stage labels.
- Applied the common BOAS training and external evaluation protocol.

## DeepSleepNet

- Adapted to six-channel, 128 Hz EEG input.
- Implemented within the common PyTorch benchmark protocol.
- Retained convolutional and bidirectional recurrent modeling.
- Evaluated frozen and fine-tuned encoder configurations.
- Selected the benchmark configuration using BOAS validation data.

## SleepDG

- Adapted the encoder input to six-channel, 128 Hz EEG.
- Modified the initial convolution kernel and stride.
- Retained the classification backbone.
- Supported shorter temporal sequences through positional embedding slicing.
- Did not use the original reconstruction and multi-domain alignment objectives.

## Interpretation

These implementations are adapted comparative benchmarks.
They are not claimed to reproduce every component of the
original published frameworks.

This summary does not replace file-level modification notices
where required by applicable upstream licenses.
