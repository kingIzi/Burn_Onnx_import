use burn::backend::libtorch::LibTorchDevice;

use crate::yolo::Yolo26;

mod bbox;
mod det;
mod yolo;

fn main() {
    let device = if tch::Cuda::is_available() {
        LibTorchDevice::Cuda(0)
    } else {
        LibTorchDevice::default()
    };

    let yolo = Yolo26::<burn::backend::LibTorch>::new("./assets/coco.names", device);
    let image = yolo.run_inference_from_image_path("./assets/bus.jpg", 0.6);
    image.save("out.png").unwrap_or_default();
}
