import onnxruntime
print(onnxruntime.__version__)
print(onnxruntime.get_device() ) 
ort_session = onnxruntime.InferenceSession("your_onnx_module_path.onnx",
providers=['CUDAExecutionProvider'])
print(ort_session.get_providers())
