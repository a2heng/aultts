//! `m2`: M2 pure-Rust frontend dump (tokens/words/readings).

use std::path::PathBuf;

use frontend::m2::M2;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut dir = PathBuf::from("weights");
    let mut mode = "tokens";
    let mut text = String::new();
    let mut stdin = false;
    let mut bench = 0usize;
    let mut repeat = 1usize;
    let mut threads = 0usize;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" => { i += 1; dir = PathBuf::from(&args[i]); }
            "--tokens" => mode = "tokens",
            "--describe" => mode = "describe",
            "--json" => mode = "json",
            "--stdin" => stdin = true,
            "--bench" => { i += 1; bench = args[i].parse().unwrap_or(10); }
            "--repeat" => { i += 1; repeat = args[i].parse().unwrap_or(1); }
            "--threads" => { i += 1; threads = args[i].parse().unwrap_or(0); }
            other => { if !other.starts_with("--") { text = other.to_string(); } }
        }
        i += 1;
    }
    let fe = M2::load(&dir).expect("load M2");
    if bench > 0 {
        let run_bench = || {
            let t0 = std::time::Instant::now();
            let mut n = 0usize;
            for _ in 0..bench {
                for _ in 0..repeat {
                    let ts = fe.tokenize(&text);
                    n += ts.tokens.len();
                }
            }
            let dt = t0.elapsed().as_secs_f64();
            println!("bench threads={} repeat={} iters={} tokens={} total={:.3}s ms/iter={:.2}",
                     if threads > 0 { threads } else { rayon::current_num_threads() },
                     repeat, bench, n, dt, dt * 1000.0 / (bench * repeat) as f64);
        };
        if threads > 0 {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads)
                .build().expect("build rayon pool");
            pool.install(run_bench);
        } else {
            run_bench();
        }
        return;
    }
    if stdin {
        use std::io::{BufRead, Write};
        let sin = std::io::stdin();
        let mut sout = std::io::stdout();
        for line in sin.lock().lines() {
            let t = line.unwrap_or_default();
            let ts = fe.tokenize(&t);
            let tok: Vec<String> = ts.tokens.iter().map(|x| x.to_string()).collect();
            let ws: Vec<String> = ts.word_start.iter().map(|x| if *x { "1".into() } else { "0".into() }).collect();
            let ss: Vec<String> = ts.syl_start.iter().map(|x| if *x { "1".into() } else { "0".into() }).collect();
            let tp: Vec<String> = ts.tail_punct.iter().map(|x| x.to_string()).collect();
            let _ = writeln!(sout, "{}\t{}\t{}\t{}\t{}\t{}",
                tok.join(","), ws.join(","), ss.join(","), tp.join(","),
                ts.words.join("|"), ts.readings.join("|"));
        }
        return;
    }
    let ts = fe.tokenize(&text);
    match mode {
        "describe" => println!("{}", fe.describe(&text)),
        "json" => {
            println!("{{\"tokens\": {:?}, \"word_start\": {:?}, \"syl_start\": {:?}, \"tail_punct\": {:?}, \"words\": {:?}, \"pos\": {:?}, \"readings\": {:?}}}",
                ts.tokens, ts.word_start, ts.syl_start, ts.tail_punct, ts.words, ts.pos, ts.readings);
        }
        _ => {
            println!("{}", ts.tokens.len());
            for k in 0..ts.tokens.len() {
                println!("{} {} {} {}", ts.tokens[k],
                    ts.word_start[k] as u8, ts.syl_start[k] as u8, ts.tail_punct[k]);
            }
        }
    }
}
