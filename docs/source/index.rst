qlearn
======

.. image:: _static/qlearn_logo.svg
   :alt: qlearn
   :width: 420px

**Quantization-aware scikit-learn models for FPGAs and edge devices, with a hardware-aware AutoML search.**

qlearn takes a fitted scikit-learn model or pipeline, lowers it to a small integer IR, quantizes it (with
optional quantization-aware fine-tuning) and generates **bit-exact** C99, Vitis/Vivado HLS C++ or plain VHDL.
Tree ensembles and neural networks come from external tools that qlearn wraps: `conifer
<https://github.com/thesps/conifer>`_ for boosted decision trees and forests, and `HGQ2
<https://github.com/calad0i/HGQ2>`_ (via `hls4ml <https://github.com/fastmachinelearning/hls4ml>`_) and
`qkeras-v3 <https://github.com/fastmachinelearning/qkerasV3>`_ for neural networks. :func:`qlearn.search`
compares all of them on one score-versus-resources Pareto front: give it a task and it finds the best
quantized model for your budget. :func:`qlearn.autoquantize` searches the per-layer quantization and layer
widths of your own Keras network, in qkeras-v3 and HGQ2, as AutoQKeras did for QKeras.

.. code-block:: python

   from sklearn.pipeline import make_pipeline
   from sklearn.preprocessing import StandardScaler
   from sklearn.naive_bayes import GaussianNB
   from qlearn import QModel, QConfig

   qm = QModel(make_pipeline(StandardScaler(), GaussianNB()),
               QConfig(input_type="ap_fixed<12,4>", weight_bits=4, act_bits=10),
               qat=True).fit(X_train, y_train)

   qm.score(X_test, y_test)          # bit-exact with the firmware
   qm.export("vhdl", "fw/")          # or "hls", "c", "json"
   qm.verify(X_test, ("c", "vhdl"))  # compile / simulate and compare with the emulator

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   installation
   quickstart

.. toctree::
   :maxdepth: 2
   :caption: User guide

   concepts
   models
   quantization
   backends
   cost
   hardware_search
   networks
   adapters

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api/index
   changelog
   contributing
