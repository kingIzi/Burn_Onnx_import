use crate::{
    bbox::{self, BoundingBox, PRED_RESULT},
    det::yolo26n::Model as Yolo26nModel,
};
use burn::{prelude::Backend, tensor::TensorData};
use imageproc::image::{DynamicImage, GenericImageView, ImageBuffer, Rgba};

const IMAGE_DIMS: usize = 3;
const INPUT_IMAGE_DIMS: usize = 4;
const Y_PRED_DIMS: usize = 2;

const INPUT_WIDTH: u64 = 640;
const INPUT_HEIGHT: u64 = 640;

const Y_PRED_SIZE: usize = 6;

pub struct Yolo26<B: Backend> {
    model: Yolo26nModel<B>,
    labels: Vec<String>,
    device: B::Device,
}

trait Detection {
    fn read_image_as_floats(path: &str) -> (Vec<i64>, Vec<f64>) {
        let img =
            tch::vision::image::load_and_resize(path, INPUT_WIDTH as i64, INPUT_HEIGHT as i64)
                .expect("Failed to read image")
                .to_kind(tch::Kind::Float)
                / 255.0;
        let img_iter = img
            .contiguous()
            .view([-1])
            .iter::<f64>()
            .expect("Failed to read image as F64");
        let shape = img.size();
        let data = Vec::<f64>::from_iter(img_iter);
        (shape, data)
    }

    fn try_image_shape<const D: usize>(
        shape: Vec<i64>,
    ) -> Result<burn::tensor::Shape, tch::TchError> {
        (shape.len() == D)
            .then(|| ())
            .ok_or(tch::TchError::Shape(format!(
                "Expected {}D tensor, got {:?}",
                D, shape
            )))?;
        let shape = shape
            .into_iter()
            .enumerate()
            .fold([0usize; D], |mut acc, x| {
                acc[x.0] = x.1 as usize;
                acc
            });

        Ok(burn::tensor::Shape::new(shape))
    }

    fn tensor_from_image_path<B: Backend>(
        img_path: &str,
        device: &B::Device,
    ) -> burn::tensor::Tensor<B, IMAGE_DIMS> {
        let (shape, data) = Self::read_image_as_floats(img_path);
        let shape = Self::try_image_shape::<IMAGE_DIMS>(shape).expect("Failed to make shape");
        let tensor =
            burn::tensor::Tensor::<B, IMAGE_DIMS>::from_data(TensorData::new(data, shape), device);
        tensor
    }

    fn offset(index: usize) -> usize {
        index * Y_PRED_SIZE
    }

    fn read_bounding_boxes_from_output_tensor<B: Backend>(
        &self,
        y_pred: burn::tensor::Tensor<B, IMAGE_DIMS>,
        threshold: f32,
    ) -> Result<Vec<BoundingBox>, burn::tensor::DataError> {
        let y_pred = y_pred.squeeze::<Y_PRED_DIMS>();
        let num_boxes = y_pred.shape()[0];
        let y_pred = y_pred.to_data().to_vec::<f32>()?;
        let boxes = self.read_bounding_boxes_from_vec(y_pred, num_boxes, threshold);
        Ok(boxes)
    }

    fn draw_bounding_boxes(
        boxes: Vec<BoundingBox>,
        image: DynamicImage,
    ) -> ImageBuffer<Rgba<u8>, Vec<u8>> {
        let image = Self::resize_with_center_crop(&image, INPUT_WIDTH as u32, INPUT_HEIGHT as u32);
        let img = boxes.iter().enumerate().fold(image, |acc, (i, bbox)| {
            let color = Self::color_from_index(i);
            let img_rect = bbox.draw_rect(&color, &acc);
            let img_text = bbox.draw_text(&color, &img_rect);
            img_text
        });
        img
    }

    fn color_from_index(index: usize) -> imageproc::image::Rgba<u8> {
        let hue = (index as f32 * 37.0) % 360.0;
        BoundingBox::hsv_to_rgba(hue, 255)
    }

    fn resize_with_center_crop(
        image: &DynamicImage,
        target_w: u32,
        target_h: u32,
    ) -> ImageBuffer<Rgba<u8>, Vec<u8>> {
        let (w, h) = image.dimensions();
        let scale = f32::max(target_w as f32 / w as f32, target_h as f32 / h as f32);
        let new_w = (w as f32 * scale).round() as u32;
        let new_h = (h as f32 * scale).round() as u32;
        let resized = imageproc::image::imageops::resize(
            image,
            new_w,
            new_h,
            imageproc::image::imageops::FilterType::CatmullRom,
        );
        let x = (new_w - target_w) / 2;
        let y = (new_h - target_h) / 2;
        imageproc::image::imageops::crop_imm(&resized, x, y, target_w, target_h).to_image()
    }

    fn read_bounding_boxes_from_vec(
        &self,
        boxes: Vec<f32>,
        num_boxes: usize,
        threshold: f32,
    ) -> Vec<BoundingBox>;
}

impl<B: Backend> Yolo26<B> {
    pub fn new(labels_path: &str, device: B::Device) -> Self {
        Self {
            model: Yolo26nModel::<B>::from_embedded(&device),
            labels: Self::read_lines(labels_path),
            device: device,
        }
    }
    pub fn run_inference_from_image_path(
        &self,
        img_path: &str,
        threshold: f32,
    ) -> ImageBuffer<Rgba<u8>, Vec<u8>> {
        let image = Self::tensor_from_image_path::<B>(img_path, &self.device);
        let image = image.unsqueeze::<INPUT_IMAGE_DIMS>();
        let y_pred = self.model.forward(image);
        let boxes = self
            .read_bounding_boxes_from_output_tensor::<B>(y_pred, threshold)
            .expect("Error occurred in function read_bounding_boxes_from_output_tensor()");
        let image = imageproc::image::open(img_path).expect("Failed to read image as buffer");
        Self::draw_bounding_boxes(boxes, image)
    }
    fn read_lines(path: &str) -> Vec<String> {
        let content = std::fs::read_to_string(path).expect("Failed to read labels from path");
        content
            .lines()
            .map(|f| f.trim().to_string())
            .collect::<Vec<_>>()
    }
}

impl<B: Backend> Detection for Yolo26<B> {
    fn read_bounding_boxes_from_vec(
        &self,
        boxes: Vec<f32>,
        num_boxes: usize,
        threshold: f32,
    ) -> Vec<BoundingBox> {
        (0..num_boxes)
            .filter(|i| {
                let offset = Self::offset(*i) + PRED_RESULT::CONFIDENCE as usize;
                let confidence = boxes[offset];
                confidence > threshold
            })
            .map(|i| {
                let offset = Self::offset(i);
                bbox::BoundingBox::create(offset, &boxes, self.labels.clone())
            })
            .collect::<Vec<_>>()
    }
}
