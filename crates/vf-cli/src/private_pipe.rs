use std::{
    env,
    fs::{self, File, OpenOptions},
    io,
    os::unix::fs::FileTypeExt,
};

pub fn open(variable: &str) -> io::Result<Option<File>> {
    let Some(value) = env::var_os(variable) else {
        return Ok(None);
    };
    let invalid = || io::Error::other("invalid comparison pipe");
    let fd = value
        .to_str()
        .and_then(|value| value.parse::<i32>().ok())
        .filter(|&fd| fd > 2)
        .ok_or_else(invalid)?;
    let path = format!("/dev/fd/{fd}");
    if !fs::metadata(&path)
        .map_err(|_| invalid())?
        .file_type()
        .is_fifo()
    {
        return Err(invalid());
    }
    let pipe = OpenOptions::new()
        .write(true)
        .open(path)
        .map_err(|_| invalid())?;
    if !pipe
        .metadata()
        .map_err(|_| invalid())?
        .file_type()
        .is_fifo()
    {
        return Err(invalid());
    }
    Ok(Some(pipe))
}
