use burn_onnx::ModelGen;

fn main() {
    ModelGen::new()
        .input("src/det/yolo26n.onnx")
        .out_dir("model/")
        .embed_states(true)
        .run_from_script();
}
