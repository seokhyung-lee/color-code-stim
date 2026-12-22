#[path = "native/bp/build.rs"]
mod bp;
#[path = "native/matching/build.rs"]
mod matching;

fn main() {
    bp::build();
    matching::build();
}
