#
# SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import os
import sys
import numpy as np
from PIL import Image

import yaml
import cv2

from easydict import EasyDict
from common import parse_path

class ImageBatcher:
    """
    Creates batches of pre-processed images.
    """

    def __init__(
        self,
        shape,
        dtype,
        exact_batches=False,
        config_file=None,
    ):
        """
        :param input: The input directory to read images from.
        :param shape: The tensor shape of the batch to prepare, either in NCHW or NHWC format.
        :param dtype: The (numpy) datatype to cast the batched data to.
        :param max_num_images: The maximum number of images to read from the directory.
        :param exact_batches: This defines how to handle a number of images that is not an exact multiple of the batch
        size. If false, it will pad the final batch with zeros to reach the batch size. If true, it will *remove* the
        last few images in excess of a batch size multiple, to guarantee batches are exact (useful for calibration).
        :param config_file: The path pointing to the Detectron 2 yaml file which describes the model.
        """

        def detr_setup(config_file: str):
            """
            Create configs and perform basic setups.
            """
            assert type(config_file)==str, f"config_file's type should be string, not {type(config_file)}"
            with open(config_file) as f:
                cfg = yaml.load(f, Loader=yaml.FullLoader)
                cfg = EasyDict(cfg)
            return cfg

        # Set up Detectron 2 model configuration.
        self.detr_cfg = detr_setup(config_file)
        self.net_scale_factor = self.detr_cfg.Normalization.net_scale_factor
        self.offsets = np.asarray(self.detr_cfg.Normalization.offsets, dtype=np.float32)
        
        # Find images in the given input path.
        self.img_pathes = parse_path(self.detr_cfg.Dataset.Path, self.detr_cfg.Dataset.Image_dir)
        
        """
        TensorRT 공식 홈페이지를 참조해보면, int8 calibration을 진행 시 약 500개 정도의 샘플만 있으면
        calibration이 잘 된다는 이야기가 있다. 이에 따라 모든 validation set을 이용하지 않고, 앞의 500개 만을 이용하여
        calibration을 진행한다.
        """
        self.img_pathes = self.img_pathes[:500]
        assert len(self.img_pathes) > 1, "이미지 파일이 없음"
        self.num_images = len(self.img_pathes)

        # Handle Tensor Shape.
        self.dtype = dtype
        self.shape = shape
        assert len(self.shape) == 4, 'shape은 4차원이여야 한다.'
        self.batch_size = shape[0]
        assert self.batch_size > 0
        self.format = None
        self.width = -1
        self.height = -1
        if self.shape[1] == 3:
            self.format = "NCHW"
            self.height = self.shape[2]
            self.width = self.shape[3]
        elif self.shape[3] == 3:
            self.format = "NHWC"
            self.height = self.shape[1]
            self.width = self.shape[2]
        assert all([self.format, self.width > 0, self.height > 0])

        if exact_batches:
            self.num_images = self.batch_size * (self.num_images // self.batch_size)
        if self.num_images < 1:
            print("Not enough images to create batches")
            sys.exit(1)
        self.img_pathes = self.img_pathes[0 : self.num_images]

        # Subdivide the list of images into batches.
        self.num_batches = 1 + int((self.num_images - 1) / self.batch_size)
        self.batches = []
        for i in range(self.num_batches):
            start = i * self.batch_size
            end = min(start + self.batch_size, self.num_images)
            self.batches.append(self.img_pathes[start:end])

        # Indices.
        self.image_index = 0
        self.batch_index = 0

    def preprocess_image(self, image_path):
        """
        The image preprocessor loads an image from disk and prepares it as needed for batching. This includes padding,
        resizing, normalization, data type casting, and transposing.
        This Image Batcher implements one algorithm for now:
        * Resizes and pads the image to fit the input size.
        :param image_path: The path to the image on disk to load.
        :return: Two values: A numpy array holding the image sample, ready to be contacatenated into the rest of the
        batch, and the resize scale used, if any.
        """

        def resize_pad(image: np.ndarray):
            """
            nvinfer에서 입력이 모델에 입력되기 전에 전처리를 거치는데, 그 과정은 다음과 같다.
            deepstream nvinfer 홈페이지와 deepstream yolo 레포지토리의 설명 및 소스코드를 참조했다.
            1. BGR2RGB
            2. 입력 이미지 사이즈 변경
                2.1 스케일링
                2.2 Crop
            3. 픽셀값 정규화
                net-scale-factor*(pixel - mean)
                위 과정에서 net-scale-factor는 1/255를 나타내고, mean값은 각 채널별 평균값을 나타내는데, config.yml에서
                offsets값이 mean값을 의미한다. 리스트에 3개의 값으로 되어 있고, 각각 RGB의 평균값을 의미한다. 이 값은 모델 학습과정에서
                정규화에 사용되는 값을 입력해야 한다. rt-detr의 경우 정규화를 x/255로 진행하기 때문에 offsets값이 0이다.
            
            Parameters:
                image (np.ndarray) : numpy 형태의 이미지
            아래 소스코드는 위 과정을 순차적으로 진행한다.
            """

            # Get characteristics.
            height, width, _ = image.shape
            resizeFactor = None
            if width!=self.width or height!=self.height:
                resizeFactor = max(self.width/width, self.height/height)
                image = cv2.resize(image, (0,0), None, resizeFactor, resizeFactor, cv2.INTER_CUBIC)
                py, px = int((image.shape[0]-self.height)*0.5), int((image.shape[1]-self.width)*0.5)
                image = image[py:py+self.height, px:px+self.width]
                
            """
            이 계산 과정은 nvinfer에서 정의한 계산과정과 다른데, 이는 net-scale-factor가 1/255일 때 가능하다.
            만약 net-scale-factor가 1/255가 아니라면 nvinfer에서 정의한 계산과정을 따라야한다.
            """
            image*=self.net_scale_factor # net_scale_factor
            image-=(self.offsets/255.)
            return image, resizeFactor
        
        image = Image.open(image_path)
        image = image.convert(mode="RGB")
        image = np.asarray(image, dtype=np.float32)
        image, scale = resize_pad(image)
        # Change HWC -> CHW.
        image = np.transpose(image, (2, 0, 1))
        # Change RGB -> BGR.
        return image, scale

    def get_batch(self):
        """
        Retrieve the batches. This is a generator object, so you can use it within a loop as:
        for batch, images in batcher.get_batch():
           ...
        Or outside of a batch with the next() function.
        :return: A generator yielding three items per iteration: a numpy array holding a batch of images, the list of
        paths to the images loaded within this batch, and the list of resize scales for each image in the batch.
        """
        for i, batch_images in enumerate(self.batches):
            batch_data = np.zeros(self.shape, dtype=self.dtype)
            batch_scales = [None] * len(batch_images)
            for i, image in enumerate(batch_images):
                self.image_index += 1
                batch_data[i], batch_scales[i] = self.preprocess_image(image)
            self.batch_index += 1
            yield batch_data, batch_images, batch_scales