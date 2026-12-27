use std::io::{self, Read};

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.iter().any(|a| a == "--info" || a == "-i") {
        println!("{}", logos_core::runtime_info());
        return;
    }

    if args.iter().any(|a| a == "--stdin") {
        let mut input = String::new();
        if let Err(err) = io::stdin().read_to_string(&mut input) {
            eprintln!("error reading stdin: {err}");
            std::process::exit(1);
        }
        println!("[logos-llm] received {} bytes from stdin", input.len());
        return;
    }

    println!("{}", logos_core::runtime_info());
    println!("Usage: logos [--info | --stdin]");
}
