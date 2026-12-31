//! Text normalization smoke test (load assets -> normalize).

use textnorm::TextNormalizer;

#[test]
fn pipeline_smoke() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../weights");
    let tn = TextNormalizer::load(dir).expect("load text normalizer");
    println!("tagger states = {}", tn.tagger_states());
    println!("zh: {:?}", tn.debug_tag("2024年12月14日，价格是3.5元。", "zh"));
    println!("en: {:?}", tn.debug_tag("It is 3.5 km, 20% off.", "en"));
    println!("en_stats: {:?}", tn.en_stats());
    println!("read_digits(12345,false) = {:?}", textnorm::read_digits("12345", false));
    println!("cardinal(2024) = {:?}", textnorm::cardinal(2024));
    println!("normalize(2024年, zh) = {:?}", tn.normalize("2024年", "zh"));
    if let Some((tagged, _)) = tn.debug_tag("3.5元", "zh") {
        println!("verbalize_raw(3.5元) = {:?}", tn.verbalize_raw(&tagged, "zh"));
    }
}
