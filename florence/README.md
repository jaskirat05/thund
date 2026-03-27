# Florence Block For Thund

This folder contains a Thund-adapted version of the Florence image annotator block.

It is derived from:

- `diffusers/Florence2-image-Annotator`

Main change:

- replace Mellon-specific `metadata={"mellon": ...}` hints with `metadata={"thund": ...}` UI hints

The execution logic remains Diffusers-native.
