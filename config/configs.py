import numpy as np
from torchvision import transforms
class config():
    def __init__(self,
                nms_thre = 0.6,
                image_thre = 0.1,
                soft_nms = False,
                oks_thre = 0.5,
                in_vis_thre = 0.0,
                bbox_file = '',
                use_gt_bbox = False,
                image_size = np.array([288,384]),
                heatmap_size = np.array([288, 384]),
                pixel_std = 200,
                num_joints_half_body = 8,
                prob_half_body = 0.0,
                scale_factor = 0.3,
                rotation_factor = 40,
                flip = True,
                transform = True,
                sigma = 6,
                use_different_joints_weight = False,
                coord_representation = 'sa-simdr',
                simdr_split_ratio=2.0,
                num_joints = 17):
    
        self.nms_thre = 0.6
        self.image_thre = 0.1
        self.soft_nms = False
        self.oks_thre = 0.5
        self.in_vis_thre = 0.0
        self.bbox_file = ''
        self.use_gt_bbox = False
        self.image_size = np.array([288,384])
        self.heatmap_size = np.array([288, 384])
        self.image_width = self.image_size[0]
        self.image_height = self.image_size[1]
        self.aspect_ratio = self.image_width * 1.0 / self.image_height
        self.pixel_std = 200
        self.num_joints_half_body = 8
        self.prob_half_body = 0.0
        self.scale_factor = 0.3
        self.rotation_factor = 40
        self.flip = True
        self.transform = transforms.Compose([transforms.ToTensor(),
                                             transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),]
                                            )
        self.sigma = 6
        self.use_different_joints_weight = False
        self.coord_representation = 'sa-simdr'
        self.simdr_split_ratio=2.0
        self.num_joints = 17
    
class model_config(config):
    def __init__(self,
                num_deconv_layers = 3,
                num_deconv_filters = [256, 256, 256],
                num_deconv_kernels = [4, 4, 4],
                head_input = 6912,
                num_joints = 17,
                final_conv_kernel = 1,
                inplanes = 64,
                deconv_with_bias = False):
        super().__init__()
        self.num_deconv_layers = num_deconv_layers
        self.num_deconv_filters = num_deconv_filters
        self.num_deconv_kernels = num_deconv_kernels
        self.head_input = head_input
        self.final_conv_kernel = 1 
        self.inplanes = 64
        self.deconv_with_bias = False