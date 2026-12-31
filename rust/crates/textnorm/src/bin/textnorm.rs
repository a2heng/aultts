use std::io::{self, BufRead};

use textnorm::TextNormalizer;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut dir = String::from("weights");
    let mut lang = String::from("zh");
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" if i + 1 < args.len() => {
                dir = args[i + 1].clone();
                i += 2;
            }
            "--lang" if i + 1 < args.len() => {
                lang = args[i + 1].clone();
                i += 2;
            }
            _ => i += 1,
        }
    }
    let tn = TextNormalizer::load(&dir).expect("load text normalizer");
    eprintln!("textnorm loaded: tagger states={}", tn.tagger_states());
    if args.iter().any(|a| a == "--stats") {
        println!("{:?}", tn.en_stats());
        return;
    }
    if args.iter().any(|a| a == "--tag") {
        let stdin = io::stdin();
        for line in stdin.lock().lines() {
            let line = line.expect("stdin");
            match tn.debug_tag(&line, &lang) {
                Some((tagged, reordered)) => {
                    println!("tag:      {tagged}");
                    println!("reorder:  {reordered}");
                    println!("out:      {}", tn.normalize(&line, &lang));
                }
                None => println!("tag: <none>"),
            }
        }
        return;
    }
    if args.iter().any(|a| a == "--verb") {
        let stdin = io::stdin();
        for line in stdin.lock().lines() {
            let line = line.expect("stdin");
            println!("{:?}", tn.verbalize_raw(&line, &lang));
        }
        return;
    }
    if args.iter().any(|a| a == "--bench") {
        let lines: Vec<String> = io::stdin()
            .lock()
            .lines()
            .map(|l| l.expect("stdin"))
            .collect();
        for s in lines.iter().take(10) {
            let _ = tn.normalize(s, &lang);
        }
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            for s in &lines {
                let _ = tn.normalize(s, &lang);
            }
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!(
            "textnorm lang={} n={} us/sent={:.1} sent/s={:.0}",
            lang,
            lines.len(),
            best / lines.len() as f64 * 1e6,
            lines.len() as f64 / best
        );
        return;
    }
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let line = line.expect("stdin");
        println!("{}", tn.normalize(&line, &lang));
    }
}
