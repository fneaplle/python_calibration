## Introduction
TensorRT의 python API를 이용하여 onnx 파일을 engine plan파일로 변경할 수 있는 스크립트입니다.</br>
TensorRT engine 파일은 TensorRT 버전과, GPU 카드에 매우 종속적이기 때문에 다른 환경에서 변경한 engine 파일을 사용가능 여부는 보장할 수 없습니다.</br>
Pytorch 모델을 TensorRT로 변경하기 위한 과정과, 그 과정에서 필요한 대략적인 지식을 정리해보았습니다. 만약 tensorrt, onnx, pytorch와 관련된 내용을 잘 알고계시다면 넘어가셔도 좋아요!

## Background
1. [TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/latest/index.html)</br>
TensorRT(이하 trt)에 대한 자세한 설명은 document에 설명되어 있습니다. 간략하게 설명하자면, pytorch, tensorflow와 같은 일반적인 딥러닝 프레임워크를 이용해 학습된 모델을 최적화하기 위한 수단입니다. 사용자가 사용하고 있는 gpu, memory 등을 참조하여 각 환경에 최적화된 모델을 생성합니다.(trt에서는 모델을 plan이라 칭합니다.) 다른 프레임워크들이 각 runtime 프로세스를 가지고 있듯이, trt도 trt runtime위에서 plan을 동작시킵니다.</br>

2. Onnx</br>
Onnx는 각각의 프레임워크별 모델을 변환하기 위한 중간 단계라고 보시면 됩니다. 이게 무슨말이냐면, 예를 들어서 pytorch를 이용해 생성한 모델을 tensorflow에서 동작하고 싶으면, pytorch -> onnx -> tensorflow 과정을 통해 모델을 변경하면 됩니다. 저희의 목적은 TensorRT로 모델을 변경하는 것이기 때문에 Pytorch -> onnx -> TensorRT가 되겠죠?</br>
onnx로 변경된 모델은 계산 그래프 형태입니다. 입력 -> 출력까지의 과정을 그래프 형태로 저장합니다. 또한 onnx 모델은 입력과 출력에 대한 정보를 저장합니다. 이는 tensorrt 모델로 변경할 때 중요한 역할을 하니 꼭 기억해두세요. 정리하면 onnx은 모델 변환을 위한 중간단계이고, "입력과 출력 정보 그리고 계산 과정을 저장하는 형태이다" 라고 기억하시면 될 것 같습니다.

3. Pytorch</br>
저희 회사에서 주로 사용하는 딥러닝 학습 프레임워크 입니다. 다들 저보다 더 전문가이실 테니까 부연설명은 하지 않고, 변환과정에서 주의해야할 만한 사항만 몇가지 첨언하겠습니다. pytorch의 모델 저장과정에서 주의해야할 만한 사항이 있습니다. pytorch는 기본적으로 pth 확장자로 모델을 serialize합니다. 이 ~~.pth파일에는 모델에서 사용하는 weight(float32)와 이 값이 저장될 layer의 이름만 포함하고 있습니다.(dict 타입입니다.) 따라서 모델을 로드할 때 스크립트 혹은 프로세스에 모델에 대한 정의가 필요합니다. 계산과정과 관련된 부가적인 정보는 포함하고 있지 않기 때문이죠!

## 1. Pytorch -> onnx</br>
이제 변환과 관련된 이야기로 넘어가보죠. 저희는 torch -> onnx -> tensorrt 변환과정을 거칠꺼예요. 이 과정에서 핵심이 되는 부분은 batch size와 onnxslim을 이용한 최적화 tensorrt python api / trtexec 명령어 사용법입니다. 먼저 torch -> onnx 변환 과정입니다. 중요한 포인트는 두가지 입니다.</br>

### 1.1 계산 그래프 추가하기</br>
이게 무슨말이냐면, onnx로 변환할 때 pytorch로 따지면 post-processing에 해당하는 부분을 계산과정에 넣어버리는 거죠. 왜이렇게 하냐면 저희는 deepstream 내부에 trt runtime을 사용하기 때문에 모델 연산 결과를 전처리하거나, 후처리하기 난감한 부분이 있습니다. 이 과정에서 모델마다 필요한 후처리 부분을 onnx 계산 그래프에 추가하면 좀 더 수월하게 변환이 가능합니다. 아래 소스코드는 변환 과정 template입니다.
```

class DeepStreamOutput(nn.Module):
    def __init__(self, img_size, use_focal_loss):
        super().__init__()
        self.img_size = img_size
        self.use_focal_loss = use_focal_loss

    def forward(self, x):
        boxes = x['pred_boxes']
        convert_matrix = torch.tensor(
            [[1, 0, 1, 0], [0, 1, 0, 1], [-0.5, 0, 0.5, 0], [0, -0.5, 0, 0.5]], dtype=boxes.dtype, device=boxes.device
        )
        boxes @= convert_matrix
        boxes *= torch.as_tensor([[*self.img_size]]).flip(1).tile([1, 2]).unsqueeze(1)
        scores = F.sigmoid(x['pred_logits']) if self.use_focal_loss else F.softmax(x['pred_logits'])[:, :, :-1]
        scores, labels = torch.max(scores, dim=-1, keepdim=True)
        return torch.cat([boxes, scores, labels.to(boxes.dtype)], dim=-1)

# 요기서 모델은 pytorch에서 load한 모델을 의미합니다.
model = nn.Sequential(model, DeepStreamOutput(img_size, use_focal_loss))
```
위와 같이 기존 모델의 출력을 입력으로 받아 몇개의 간단한 처리를 진행한 후 다시 출력을 하는 모듈을 이용해 계산그래프를 다시 생성할 수 있어요!

### 1.2 batch size(with dynamic shape)</br>
onnx로 모델을 변환할 때 batch size에 있어 두가지 방법 중 하나를 선택할 수 있어요. static batch size와 dynamic batch size입니다. onnx 혹은 tensorrt runtime을 이용한 모델 추론 소스코드를 작성하다 보면 신기한 점을 한가지 볼 수 있는데요. 바로 입력 데이터를 받을 메모리 공간을 미리 할당해 놓는 거예요. host(cpu 메모리) 혹은 gpu 메모리에 미리 공간을 필요한 만큼 할당 한 후 그 공간을 계속 재사용함으로써 모델 추론을 진행합니다. trt의 모델 최적화 입장에서 보면 batch size가 최적호 과정에서 매우 중요한 역할을 한다고 설명되어 있는데, 자세한 내용은 공식홈페이지를 참조하세요. 이처럼 batch size는 추론 과정의 메모리 할당 혹은 모델 최적화 과정에서 매우 중요한 역할을 합니다. dynamic batch size는 무엇을 의미할까요? 바로 런타임 환경에서 batch size가 결정되는 경우입니다. dynamic으로 export한 [onnx visualization](https://netron.app/) 그래프를 보면 batch size가 -1로 되어 있는 것을 볼 수 있는데, 이것이 바로 런타임 중에 데이터 크기(배치 크기)가 결정됨을 의미합니다. 그렇다면 모델 최적화에 dynamic은 못쓰는 게 아닌가? 걱정하실 수 있는데 이는 아래에 설명해 놓겠습니다.

### 1.3 torch.onnx.export</br>
저희는 학습이 완료된 pytorch 모델을 torch.onnx.export를 이용해서 변환합니다. 사용 방법은 엄청 간단하니, [공식 홈페이지](https://docs.pytorch.org/docs/stable/onnx_torchscript.html#torch.onnx.export) 를 참조하세요. 이 함수를 사용할 때 중요한 점중 하나가 바로, batch size를 결정할 수 있고, input & output layer의 이름을 결정할 수 있다는 점입니다. 이 이름들은 추후 trt 모델로 변환할 때 꼭!! 사용되니까요 기억해두셔야합니다.(잊어버렸어도! visualizer를 통해서 다시 확인할 수 있으니 걱정하세요.) 대략적인 변환 과정은 아래와 같아요.</br>
step 1. 모델 정의하기.</br>
step 2. 모델에 들어갈 랜덤 텐서 값 정의하기.</br>
step 3. torch.onnx.export를 이용해 계산 그래프 만들고 하드디스크에 onnx 파일 생성하기</br>
step 4.(optional) onnxslim을 이용해 최적화하기</br>

### 1.4(optional) onnxslim을 이용한 모델 최적화</br>
그래프로 만들어져 있다는 뜻은 곧 최적화가 가능하다는 의미입니다. 말이 최적화지 그냥 동일한 결과가 나올 수 있는데, 계산을 여러번 하는거면 한번만 하게 만들자 이거예요. 그래프는 값이 변화해가면서 진행하는 길이기 때문에, 어떤 [훌륭한 개발자들](https://github.com/inisis/OnnxSlim) 아주 쉽게 인터페이스를 지원해주십니다. serialize를 완료한 onnx 파일을 다시 load하여, onnxslim.simplify api를 이용해 모델을 너무너무 쉽게 최적화할 수 있습니다.
</br>

## 2. Onnx -> TensorRT
이렇게 torch -> onnx 변환에 관한 대략적인 설명을 완료했습니다. 이제부터 onnx -> tensorrt로 변환하는 과정을 간단하게 살펴보도록 합니다. 먼저 onnx를 tensorrt로 변환하는 방법은 크게 두가지가 있습니다. TensorRT에서 지원하는 api를 이용하기(c++ / python). trtexec 커맨드를 이용하기. 저희는 두가지를 모두 살펴보도록 하겠습니다.

### 2.1 trtexec를 이용한 모델 변환
trtexec는 엄청나게 강력한 프로그램이예요. trtexec를 이용해 모델의 벤치마킹도 할 수 있고, 모델 변환도 할 수 있고, 최적화도 진행하는 등 trt에서 지원하는 거의 모든 api를 사용할 수 있습니다. 자세한 내용은 [링크](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/best-practices.html)를 참조하세요! 그 많은 내용 중에서 저희는 모델 변환 부분을 살펴보겠습니다. 너무 간단해서 별거 다룰게 없어요. 아래 명령어는 변환 명령어입니다.
```
# static batch일 경우
# 주의할 점은 int8을 경우 cache 파일도 같이 넣어주어야 함
trtexec --onnx=<onnx file name> --saveEngine=<save engine name> [--fp16|--fp32|--int8]

# dynamic batch일 경우
trtexec --onnx=<onnx file name> --saveEngine=<save engine name> --minShapes=<input layer name>:<batch>:<height>:<width>:<channel> --optShapes=<input layer name>:<batch>:<height>:<width>:<channel> --minShapes=<input layer name>:<batch>:<height>:<width>:<channel> [--fp32|--fp16|--int8]
```
위 실행 명령에서 주의깊게 봐야할 부분이 바로 min, max, optshapes입니다!! dynamic으로 onnx 모델을 export할 경우 trt모델에 입력으로 들어갈 batch의 범위를 지정해주어야하는데요! trt는 이 범위를 이용해서 모델 최적화를 진행합니다.(trt version 10으로 올라오면서 network 정의는 무조건 dynamic shape으로 적용된다고 하네요.)</br></br>
그리고 int8 calibration을 진행할 경우 각 모델 레이어 출력의 scale을 저장하고 있는 cache 파일이 있어야 가능합니다. 이 부분은 아래에서 설명하겠습니다!!

### 2.2 int8 model.cache의 정체
trt int8 calibration을 진행하다보면 항상 마주치는 녀석이 .cache입니다. 이 녀석의 정체를 알려면 float32 -> int8로 모델을 변환하는 과정을 간략하게 알아야합니다. 자료형이 의미하듯이 float32가 표현할 수 있는 숫자 범위는 약 -3.4028235 × 10^38 ~ +3.4028235 × 10^38입니다. 반면 int8의 숫자범위는 -127 ~ 128 이지요. 모델이 잘 학습되어있다는 가정하에, 각 모델 레이어의 출력 범위는 일정할 것이고(실제 float32 표현범위를 골고루 쓰지 않는 다는 의미입니다. 정해진 범위만 출력한다는 의미), 이 범위를 int8 표현범위로 casting해주는 역할이 바로 scaler의 역할입니다. .cache파일을 보면
```
# example of test.cache
/0/backbone/conv1/conv1_1/conv/Conv_output_0: 3d3e3d02
/0/backbone/conv1/conv1_1/act/Relu_output_0: 3d17d05c
/0/backbone/conv1/conv1_2/conv/Conv_output_0: 3d6dc0a0
```
이런 식으로 되어있는데 이게 `layer name:scale` 입니다. 이 cache 파일을 이용하여 모델 각 레이어의 출력 범위를 조절하고, 그 결과로 int8 calibration이 완료될 수 있는 것이지요.

### 2.3 int8 calibration
int8로 모델을 변경하기 위해선 .cache파일을 만들어야한다고 언급했었습니다. 그렇다면 .cache파일은 어떤 과정을 통해서 만들어질까요? 먼저 네트워크를 정의합니다. onnx파일을 통해 모델의 구조를 알 수 있으니 onnx 파일에 있는 정보를 기반으로 네트워크 구성을 진행합니다.(정확하게는 onnx parser를 이용해, trt plan을 구성합니다.) 이후 모델에 일정양의 데이터를 흘려보냄으로써 각 레이어별 scale을 구합니다.(공식홈페이지에서는 실험적으로 약 500개 정도의 데이터가 있으면 괜찮은 scale을 구할 수 있다고 합니다.) 아! 그 전에 모델에 데이터를 흘려보낼 수 있는 데이터 로더를 구성해야하는데, 이는 [예제 소스코드](https://github.com/NVIDIA/TensorRT/blob/release/10.10/samples/python/detectron2/build_engine.py)에 아주 자세하게 기술되어 있으니, 참조바랍니다. 저희 소스코드도 `build_engine.py`에 똑같이 구성해 놓았으니, 참조바랍니다. 이후 .py 스크립트를 실행하면 trt runtime이 진행되면서 engine 파일을 생성하게 됩니다.

```
python3 build_engine.py --onnx <onnx file path> --engine <save engine file path> --precision <fp32|fp16|int8> --calib_cache <.cache file path for saving> -c <int8 calibration config file> --calib_batch_size <batch size for calibration>
```

## References
#### https://github.com/NVIDIA/TensorRT
#### https://docs.nvidia.com/deeplearning/tensorrt/latest/
#### https://github.com/marcoslucianops/DeepStream-Yolo
#### https://docs.nvidia.com/metropolis/deepstream/dev-guide/text/DS_plugin_gst-nvinfer.html

