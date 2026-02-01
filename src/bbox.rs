use imageproc::image::{ImageBuffer, Rgba};

#[derive(Debug)]
pub struct BoundingBox {
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    confidence: f32,
    class_id: i32,
    class_name: String,
}

pub enum PRED_RESULT {
    X_CENTER = 0,
    Y_CENTER = 1,
    WIDTH = 2,
    HEIGHT = 3,
    CONFIDENCE = 4,
    CLASS = 5,
}

static FONT_DATA: &[u8] = include_bytes!("../assets/Roboto/static/Roboto-Regular.ttf");

impl BoundingBox {
    pub fn x1(&self) -> f32 {
        self.x1.clone()
    }
    pub fn y1(&self) -> f32 {
        self.y1.clone()
    }
    pub fn x2(&self) -> f32 {
        self.x2.clone()
    }
    pub fn y2(&self) -> f32 {
        self.y2.clone()
    }
    pub fn confidence(&self) -> f32 {
        self.confidence.clone()
    }
    pub fn class_id(&self) -> i32 {
        self.class_id.clone()
    }
    pub fn class_name(&self) -> String {
        self.class_name.clone()
    }
    pub fn create(offset: usize, y_pred: &Vec<f32>, labels: Vec<String>) -> BoundingBox {
        let x1 = y_pred[offset + PRED_RESULT::X_CENTER as usize];
        let y1 = y_pred[offset + PRED_RESULT::Y_CENTER as usize];
        let x2 = y_pred[offset + PRED_RESULT::WIDTH as usize];
        let y2 = y_pred[offset + PRED_RESULT::HEIGHT as usize];
        let confidence = y_pred[offset + PRED_RESULT::CONFIDENCE as usize];
        let class_id = y_pred[offset + PRED_RESULT::CLASS as usize] as usize;
        let class_name = labels
            .get(class_id)
            .map(|f| f.clone())
            .unwrap_or(String::from("unknown"));

        BoundingBox {
            x1,
            y1,
            x2,
            y2,
            confidence,
            class_id: class_id as i32,
            class_name: class_name,
        }
    }
    pub fn hsv_to_rgba(h: f32, alpha: u8) -> Rgba<u8> {
        let s = 1.0;
        let v = 1.0;

        let c = v * s;
        let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
        let m = v - c;

        let (r, g, b) = match h as i32 {
            0..=59 => (c, x, 0.0),
            60..=119 => (x, c, 0.0),
            120..=179 => (0.0, c, x),
            180..=239 => (0.0, x, c),
            240..=299 => (x, 0.0, c),
            _ => (c, 0.0, x),
        };

        Rgba([
            ((r + m) * 255.0) as u8,
            ((g + m) * 255.0) as u8,
            ((b + m) * 255.0) as u8,
            alpha,
        ])
    }
    pub fn draw_rect(
        &self,
        color: &imageproc::image::Rgba<u8>,
        img: &ImageBuffer<Rgba<u8>, Vec<u8>>,
    ) -> ImageBuffer<Rgba<u8>, Vec<u8>> {
        let rect = imageproc::rect::Rect::at(self.x1 as i32, self.y1 as i32)
            .of_size((self.x2 - self.x1) as u32, (self.y2 - self.y1) as u32);
        imageproc::drawing::draw_hollow_rect(img, rect, *color)
    }
    pub fn draw_text(
        &self,
        color: &imageproc::image::Rgba<u8>,
        img: &ImageBuffer<Rgba<u8>, Vec<u8>>,
    ) -> ImageBuffer<Rgba<u8>, Vec<u8>> {
        let x = self.x1 as i32;
        let y = (self.y1 - 20.0 as f32) as i32;
        let font = ab_glyph::FontVec::try_from_vec(Vec::from(FONT_DATA))
            .expect("Failed to load Font from FontVec");
        let scale = ab_glyph::PxScale::from(20.0);
        let confidence = format!("{:.2}", self.confidence);
        let text = format!("{} {}", self.class_name, confidence);
        imageproc::drawing::draw_text(img, *color, x, y, scale, &font, text.as_str())
    }
}
