//! Minimal Darwin/POSIX std.Io implementation for iOS/iPadOS (avoids Zig 0.17 std.Io.Threaded.spawnDarwin iOS bug).
const std = @import("std");
const Io = std.Io;
const Dir = Io.Dir;
const File = Io.File;
const c = std.c;

extern "c" fn openat(dirfd: c_int, path: [*:0]const u8, oflag: c_int, ...) c_int;
extern "c" fn fstat(fd: c_int, buf: *c.Stat) c_int;
extern "c" fn fstatat(dirfd: c_int, path: [*:0]const u8, buf: *c.Stat, flag: c_int) c_int;
extern "c" fn pread(fd: c_int, buf: *anyopaque, count: usize, offset: i64) isize;
extern "c" fn read(fd: c_int, buf: *anyopaque, count: usize) isize;
extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
extern "c" fn arc4random_buf(buf: *anyopaque, nbytes: usize) void;
extern "c" fn nanosleep(req: *const c.timespec, rem: ?*c.timespec) c_int;

pub fn io() Io {
    return .{ .userdata = null, .vtable = &vtable };
}

fn toPathZ(buf: *[std.posix.PATH_MAX]u8, sub: []const u8) error{NameTooLong}![:0]const u8 {
    if (sub.len >= buf.len) return error.NameTooLong;
    @memcpy(buf[0..sub.len], sub);
    buf[sub.len] = 0;
    return buf[0..sub.len :0];
}

fn statFromC(st: c.Stat) File.Stat {
    const mode = st.mode;
    const fmt = mode & c.S.IFMT;
    const kind: File.Kind = switch (fmt) {
        c.S.IFREG => .file,
        c.S.IFDIR => .directory,
        c.S.IFLNK => .sym_link,
        c.S.IFCHR => .character_device,
        c.S.IFBLK => .block_device,
        c.S.IFIFO => .named_pipe,
        c.S.IFSOCK => .unix_domain_socket,
        else => .unknown,
    };
    const mtime_ns: i96 = @as(i96, st.mtimespec.sec) * 1_000_000_000 + @as(i96, st.mtimespec.nsec);
    const ctime_ns: i96 = @as(i96, st.ctimespec.sec) * 1_000_000_000 + @as(i96, st.ctimespec.nsec);
    const atime_ns: i96 = @as(i96, st.atimespec.sec) * 1_000_000_000 + @as(i96, st.atimespec.nsec);
    return .{
        .inode = st.ino,
        .nlink = st.nlink,
        .size = @intCast(st.size),
        .permissions = @enumFromInt(mode & 0o7777),
        .kind = kind,
        .atime = .{ .nanoseconds = atime_ns },
        .mtime = .{ .nanoseconds = mtime_ns },
        .ctime = .{ .nanoseconds = ctime_ns },
        .block_size = @intCast(st.blksize),
    };
}

fn dirOpenFile(_: ?*anyopaque, dir: Dir, sub_path: []const u8, _: Dir.OpenFileOptions) File.OpenError!File {
    var buf: [std.posix.PATH_MAX]u8 = undefined;
    const z = toPathZ(&buf, sub_path) catch return error.NameTooLong;
    const fd = openat(dir.handle, z.ptr, @bitCast(c.O{ .ACCMODE = .RDONLY, .CLOEXEC = true }));
    if (fd < 0) return switch (c.errno(fd)) {
        .NOENT => error.FileNotFound,
        .ACCES, .PERM => error.AccessDenied,
        .ISDIR => error.IsDir,
        .NOTDIR => error.NotDir,
        .NAMETOOLONG => error.NameTooLong,
        .MFILE => error.ProcessFdQuotaExceeded,
        .NFILE => error.SystemFdQuotaExceeded,
        else => error.Unexpected,
    };
    return .{ .handle = fd, .flags = .{ .nonblocking = false } };
}

fn dirOpenDir(_: ?*anyopaque, dir: Dir, sub_path: []const u8, _: Dir.OpenOptions) Dir.OpenError!Dir {
    var buf: [std.posix.PATH_MAX]u8 = undefined;
    const z = toPathZ(&buf, sub_path) catch return error.NameTooLong;
    const fd = openat(dir.handle, z.ptr, @bitCast(c.O{ .ACCMODE = .RDONLY, .DIRECTORY = true, .CLOEXEC = true }));
    if (fd < 0) return switch (c.errno(fd)) {
        .NOENT => error.FileNotFound,
        .ACCES, .PERM => error.AccessDenied,
        .NOTDIR => error.NotDir,
        .NAMETOOLONG => error.NameTooLong,
        else => error.Unexpected,
    };
    return .{ .handle = fd };
}

fn dirClose(_: ?*anyopaque, dirs: []const Dir) void {
    for (dirs) |d| _ = c.close(d.handle);
}

fn dirStat(_: ?*anyopaque, dir: Dir) Dir.StatError!Dir.Stat {
    var st: c.Stat = undefined;
    if (fstat(dir.handle, &st) != 0) return error.Unexpected;
    return statFromC(st);
}

fn dirStatFile(_: ?*anyopaque, dir: Dir, sub_path: []const u8, _: Dir.StatFileOptions) Dir.StatFileError!File.Stat {
    var buf: [std.posix.PATH_MAX]u8 = undefined;
    const z = toPathZ(&buf, sub_path) catch return error.NameTooLong;
    var st: c.Stat = undefined;
    if (fstatat(dir.handle, z.ptr, &st, 0) != 0) return switch (c.errno(-1)) {
        .NOENT => error.FileNotFound,
        .ACCES, .PERM => error.AccessDenied,
        .NOTDIR => error.NotDir,
        else => error.Unexpected,
    };
    return statFromC(st);
}

fn dirAccess(_: ?*anyopaque, dir: Dir, sub_path: []const u8, _: Dir.AccessOptions) Dir.AccessError!void {
    var buf: [std.posix.PATH_MAX]u8 = undefined;
    const z = toPathZ(&buf, sub_path) catch return error.NameTooLong;
    var st: c.Stat = undefined;
    if (fstatat(dir.handle, z.ptr, &st, 0) != 0) return error.FileNotFound;
}

fn fileStat(_: ?*anyopaque, file: File) File.StatError!File.Stat {
    var st: c.Stat = undefined;
    if (fstat(file.handle, &st) != 0) return error.Unexpected;
    return statFromC(st);
}

fn fileLength(_: ?*anyopaque, file: File) File.LengthError!u64 {
    var st: c.Stat = undefined;
    if (fstat(file.handle, &st) != 0) return error.Unexpected;
    return @intCast(st.size);
}

fn fileClose(_: ?*anyopaque, files: []const File) void {
    for (files) |f| _ = c.close(f.handle);
}

fn fileReadPositional(_: ?*anyopaque, file: File, data: []const []u8, offset: u64) File.ReadPositionalError!usize {
    var total: usize = 0;
    var off = offset;
    for (data) |slice| {
        if (slice.len == 0) continue;
        const n = pread(file.handle, slice.ptr, slice.len, @intCast(off));
        if (n < 0) return error.InputOutput;
        const un: usize = @intCast(n);
        total += un;
        off += un;
        if (un < slice.len) break;
    }
    return total;
}

fn fileSeekBy(_: ?*anyopaque, file: File, rel: i64) File.SeekError!void {
    if (lseek(file.handle, rel, c.SEEK.CUR) < 0) return error.Unseekable;
}

fn fileSeekTo(_: ?*anyopaque, file: File, abs: u64) File.SeekError!void {
    if (lseek(file.handle, @intCast(abs), c.SEEK.SET) < 0) return error.Unseekable;
}

fn fileMemoryMapCreate(_: ?*anyopaque, file: File, opts: File.MemoryMap.CreateOptions) File.MemoryMap.CreateError!File.MemoryMap {
    const prot: c.PROT = .{ .READ = opts.protection.read, .WRITE = opts.protection.write };
    const flags: c.MAP = .{ .TYPE = .PRIVATE };
    const ptr = c.mmap(null, opts.len, prot, flags, file.handle, @intCast(opts.offset));
    if (ptr == c.MAP_FAILED) return error.OutOfMemory;
    const aligned: [*]align(std.heap.page_size_min) u8 = @ptrCast(@alignCast(ptr));
    return .{
        .file = file,
        .offset = opts.offset,
        .memory = aligned[0..opts.len],
        .section = {},
    };
}

fn fileMemoryMapDestroy(_: ?*anyopaque, mm: *File.MemoryMap) void {
    if (mm.memory.len > 0) _ = c.munmap(mm.memory.ptr, mm.memory.len);
    mm.memory = &.{};
}

fn fileMemoryMapRead(_: ?*anyopaque, _: *File.MemoryMap) File.ReadPositionalError!void {}
fn fileMemoryMapWrite(_: ?*anyopaque, _: *File.MemoryMap) File.WritePositionalError!void {}

fn operate(_: ?*anyopaque, op: Io.Operation) Io.Cancelable!Io.Operation.Result {
    switch (op) {
        .file_read_streaming => |r| {
            var total: usize = 0;
            for (r.data) |slice| {
                if (slice.len == 0) continue;
                const n = read(r.file.handle, slice.ptr, slice.len);
                if (n < 0) return .{ .file_read_streaming = error.InputOutput };
                const un: usize = @intCast(n);
                total += un;
                if (un < slice.len) break;
            }
            if (total == 0) return .{ .file_read_streaming = error.EndOfStream };
            return .{ .file_read_streaming = total };
        },
        else => @panic("ios_io: unsupported Io.Operation"),
    }
}

fn asyncEager(_: ?*anyopaque, result: []u8, _: std.mem.Alignment, context: []const u8, _: std.mem.Alignment, start: *const fn (*const anyopaque, *anyopaque) void) ?*Io.AnyFuture {
    start(context.ptr, result.ptr);
    return null;
}

fn groupAsyncEager(_: ?*anyopaque, _: *Io.Group, context: []const u8, _: std.mem.Alignment, start: *const fn (*const anyopaque) void) void {
    start(context.ptr);
}

fn nowFn(_: ?*anyopaque, clock: Io.Clock) Io.Timestamp {
    var ts: c.timespec = undefined;
    const cid: c.clockid_t = switch (clock) {
        .real => .REALTIME,
        .awake, .boot, .cpu_process, .cpu_thread => .MONOTONIC,
    };
    _ = c.clock_gettime(cid, &ts);
    return .{ .nanoseconds = @as(i96, ts.sec) * 1_000_000_000 + @as(i96, ts.nsec) };
}

fn sleepFn(_: ?*anyopaque, timeout: Io.Timeout) Io.Cancelable!void {
    const ns: i96 = switch (timeout) {
        .none => return,
        .duration => |d| d.raw.nanoseconds,
        .deadline => |dl| dl.raw.nanoseconds - nowFn(null, dl.clock).nanoseconds,
    };
    if (ns <= 0) return;
    const req: c.timespec = .{
        .sec = @intCast(@divTrunc(ns, 1_000_000_000)),
        .nsec = @intCast(@rem(ns, 1_000_000_000)),
    };
    _ = nanosleep(&req, null);
}

fn randomFn(_: ?*anyopaque, buf: []u8) void {
    if (buf.len > 0) arc4random_buf(buf.ptr, buf.len);
}

fn randomSecureFn(_: ?*anyopaque, buf: []u8) Io.RandomSecureError!void {
    if (buf.len > 0) arc4random_buf(buf.ptr, buf.len);
}

fn noopCrash(_: ?*anyopaque) void {}
fn noopRecancel(_: ?*anyopaque) void {}
fn swapCancel(_: ?*anyopaque, new: Io.CancelProtection) Io.CancelProtection {
    return new;
}
fn checkCancel(_: ?*anyopaque) Io.Cancelable!void {}
fn noopAwait(_: ?*anyopaque, _: *Io.AnyFuture, _: []u8, _: std.mem.Alignment) void {}
fn noopGroupAwait(_: ?*anyopaque, _: *Io.Group, _: *anyopaque) Io.Cancelable!void {}
fn noopGroupCancel(_: ?*anyopaque, _: *Io.Group, _: *anyopaque) void {}
fn noopFutexWait(_: ?*anyopaque, _: *const u32, _: u32, _: Io.Timeout) Io.Cancelable!void {}
fn noopFutexWaitU(_: ?*anyopaque, _: *const u32, _: u32) void {}
fn noopFutexWake(_: ?*anyopaque, _: *const u32, _: u32) void {}
fn noopBatchAwait(_: ?*anyopaque, _: *Io.Batch) Io.Cancelable!void {}
fn noopBatchAwaitC(_: ?*anyopaque, _: *Io.Batch, _: Io.Timeout) Io.Batch.AwaitConcurrentError!void {}
fn noopBatchCancel(_: ?*anyopaque, _: *Io.Batch) void {}
fn concurrentUnavail(_: ?*anyopaque, _: usize, _: std.mem.Alignment, _: []const u8, _: std.mem.Alignment, _: *const fn (*const anyopaque, *anyopaque) void) Io.ConcurrentError!*Io.AnyFuture {
    return error.ConcurrencyUnavailable;
}
fn groupConcurrentUnavail(_: ?*anyopaque, _: *Io.Group, _: []const u8, _: std.mem.Alignment, _: *const fn (*const anyopaque) void) Io.ConcurrentError!void {
    return error.ConcurrencyUnavailable;
}

const vtable: Io.VTable = .{
    .crashHandler = noopCrash,
    .async = asyncEager,
    .concurrent = concurrentUnavail,
    .await = noopAwait,
    .cancel = noopAwait,
    .groupAsync = groupAsyncEager,
    .groupConcurrent = groupConcurrentUnavail,
    .groupAwait = noopGroupAwait,
    .groupCancel = noopGroupCancel,
    .recancel = noopRecancel,
    .swapCancelProtection = swapCancel,
    .checkCancel = checkCancel,
    .futexWait = noopFutexWait,
    .futexWaitUncancelable = noopFutexWaitU,
    .futexWake = noopFutexWake,
    .operate = operate,
    .batchAwaitAsync = noopBatchAwait,
    .batchAwaitConcurrent = noopBatchAwaitC,
    .batchCancel = noopBatchCancel,
    .dirCreateDir = struct { fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.Permissions) Dir.CreateDirError!void { return error.AccessDenied; } }.f,
    .dirCreateDirPath = struct { fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.Permissions) Dir.CreateDirPathError!Dir.CreatePathStatus { return error.AccessDenied; } }.f,
    .dirCreateDirPathOpen = struct { fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.Permissions, _: Dir.OpenOptions) Dir.CreateDirPathOpenError!Dir { return error.AccessDenied; } }.f,
    .dirOpenDir = dirOpenDir,
    .dirStat = dirStat,
    .dirStatFile = dirStatFile,
    .dirAccess = dirAccess,
    .dirCreateFile = struct { fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.CreateFileOptions) File.OpenError!File { return error.AccessDenied; } }.f,
    .dirCreateFileAtomic = struct { fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.CreateFileAtomicOptions) Dir.CreateFileAtomicError!File.Atomic { return error.AccessDenied; } }.f,
    .dirOpenFile = dirOpenFile,
    .dirClose = dirClose,
    .dirRead = struct { fn f(_: ?*anyopaque, _: *Dir.Reader, _: []Dir.Entry) Dir.Reader.Error!usize { return 0; } }.f,
    .dirRealPath = struct { fn f(_: ?*anyopaque, _: Dir, _: []u8) Dir.RealPathError!usize { return error.Unexpected; } }.f,
    .dirRealPathFile = struct { fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: []u8) Dir.RealPathFileError!usize { return error.Unexpected; } }.f,
    .dirDeleteFile = struct { fn f(_: ?*anyopaque, _: Dir, _: []const u8) Dir.DeleteFileError!void { return error.AccessDenied; } }.f,
    .dirDeleteDir = struct { fn f(_: ?*anyopaque, _: Dir, _: []const u8) Dir.DeleteDirError!void { return error.AccessDenied; } }.f,
    .dirRename = struct { fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir, _: []const u8) Dir.RenameError!void { return error.AccessDenied; } }.f,
    .dirRenamePreserve = struct { fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir, _: []const u8) Dir.RenamePreserveError!void { return error.AccessDenied; } }.f,
    .dirSymLink = struct { fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: []const u8, _: Dir.SymLinkFlags) Dir.SymLinkError!void { return error.AccessDenied; } }.f,
    .dirReadLink = struct { fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: []u8) Dir.ReadLinkError!usize { return error.Unexpected; } }.f,
    .dirSetOwner = struct { fn f(_: ?*anyopaque, _: Dir, _: ?File.Uid, _: ?File.Gid) Dir.SetOwnerError!void { return error.AccessDenied; } }.f,
    .dirSetFileOwner = struct { fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: ?File.Uid, _: ?File.Gid, _: Dir.SetFileOwnerOptions) Dir.SetFileOwnerError!void { return error.AccessDenied; } }.f,
    .dirSetPermissions = struct { fn f(_: ?*anyopaque, _: Dir, _: Dir.Permissions) Dir.SetPermissionsError!void { return error.AccessDenied; } }.f,
    .dirSetFilePermissions = struct { fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: File.Permissions, _: Dir.SetFilePermissionsOptions) Dir.SetFilePermissionsError!void { return error.AccessDenied; } }.f,
    .dirSetTimestamps = struct { fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir.SetTimestampsOptions) Dir.SetTimestampsError!void { return error.AccessDenied; } }.f,
    .dirHardLink = struct { fn f(_: ?*anyopaque, _: Dir, _: []const u8, _: Dir, _: []const u8, _: Dir.HardLinkOptions) Dir.HardLinkError!void { return error.AccessDenied; } }.f,
    .fileStat = fileStat,
    .fileLength = fileLength,
    .fileClose = fileClose,
    .fileWritePositional = struct { fn f(_: ?*anyopaque, _: File, _: []const u8, _: []const []const u8, _: usize, _: u64) File.WritePositionalError!usize { return error.AccessDenied; } }.f,
    .fileWriteFileStreaming = struct { fn f(_: ?*anyopaque, _: File, _: []const u8, _: *Io.File.Reader, _: Io.Limit) File.Writer.WriteFileError!usize { return error.AccessDenied; } }.f,
    .fileWriteFilePositional = struct { fn f(_: ?*anyopaque, _: File, _: []const u8, _: *Io.File.Reader, _: Io.Limit, _: u64) File.WritePositionalError!usize { return error.AccessDenied; } }.f,
    .fileReadPositional = fileReadPositional,
    .fileSeekBy = fileSeekBy,
    .fileSeekTo = fileSeekTo,
    .fileSync = struct { fn f(_: ?*anyopaque, _: File) File.SyncError!void {} }.f,
    .fileIsTty = struct { fn f(_: ?*anyopaque, _: File) Io.Cancelable!bool { return false; } }.f,
    .fileEnableAnsiEscapeCodes = struct { fn f(_: ?*anyopaque, _: File) File.EnableAnsiEscapeCodesError!void {} }.f,
    .fileSupportsAnsiEscapeCodes = struct { fn f(_: ?*anyopaque, _: File) Io.Cancelable!bool { return false; } }.f,
    .fileSetLength = struct { fn f(_: ?*anyopaque, _: File, _: u64) File.SetLengthError!void { return error.AccessDenied; } }.f,
    .fileSetOwner = struct { fn f(_: ?*anyopaque, _: File, _: ?File.Uid, _: ?File.Gid) File.SetOwnerError!void { return error.AccessDenied; } }.f,
    .fileSetPermissions = struct { fn f(_: ?*anyopaque, _: File, _: File.Permissions) File.SetPermissionsError!void { return error.AccessDenied; } }.f,
    .fileSetTimestamps = struct { fn f(_: ?*anyopaque, _: File, _: File.SetTimestampsOptions) File.SetTimestampsError!void { return error.AccessDenied; } }.f,
    .fileLock = struct { fn f(_: ?*anyopaque, _: File, _: File.Lock) File.LockError!void {} }.f,
    .fileTryLock = struct { fn f(_: ?*anyopaque, _: File, _: File.Lock) File.LockError!bool { return true; } }.f,
    .fileUnlock = struct { fn f(_: ?*anyopaque, _: File) void {} }.f,
    .fileDowngradeLock = struct { fn f(_: ?*anyopaque, _: File) File.DowngradeLockError!void {} }.f,
    .fileRealPath = struct { fn f(_: ?*anyopaque, _: File, _: []u8) File.RealPathError!usize { return error.Unexpected; } }.f,
    .fileHardLink = struct { fn f(_: ?*anyopaque, _: File, _: Dir, _: []const u8, _: File.HardLinkOptions) File.HardLinkError!void { return error.AccessDenied; } }.f,
    .fileMemoryMapCreate = fileMemoryMapCreate,
    .fileMemoryMapDestroy = fileMemoryMapDestroy,
    .fileMemoryMapSetLength = struct { fn f(_: ?*anyopaque, _: *File.MemoryMap, _: usize) File.MemoryMap.SetLengthError!void { return error.Unexpected; } }.f,
    .fileMemoryMapRead = fileMemoryMapRead,
    .fileMemoryMapWrite = fileMemoryMapWrite,
    .processExecutableOpen = struct { fn f(_: ?*anyopaque, _: Dir.OpenFileOptions) std.process.OpenExecutableError!File { return error.AccessDenied; } }.f,
    .processExecutablePath = struct { fn f(_: ?*anyopaque, _: []u8) std.process.ExecutablePathError!usize { return error.Unexpected; } }.f,
    .lockStderr = struct { fn f(_: ?*anyopaque, _: ?Io.Terminal.Mode) Io.Cancelable!Io.LockedStderr { unreachable; } }.f,
    .tryLockStderr = struct { fn f(_: ?*anyopaque, _: ?Io.Terminal.Mode) Io.Cancelable!?Io.LockedStderr { return null; } }.f,
    .unlockStderr = struct { fn f(_: ?*anyopaque) void {} }.f,
    .processCurrentPath = struct { fn f(_: ?*anyopaque, _: []u8) std.process.CurrentPathError!usize { return error.Unexpected; } }.f,
    .processSetCurrentDir = struct { fn f(_: ?*anyopaque, _: Dir) std.process.SetCurrentDirError!void { return error.AccessDenied; } }.f,
    .processSetCurrentPath = struct { fn f(_: ?*anyopaque, _: []const u8) std.process.SetCurrentPathError!void { return error.AccessDenied; } }.f,
    .processReplace = struct { fn f(_: ?*anyopaque, _: std.process.ReplaceOptions) std.process.ReplaceError { return error.AccessDenied; } }.f,
    .processSpawn = struct { fn f(_: ?*anyopaque, _: std.process.SpawnOptions) std.process.SpawnError!std.process.Child { return error.AccessDenied; } }.f,
    .childWait = struct { fn f(_: ?*anyopaque, _: *std.process.Child) std.process.Child.WaitError!std.process.Child.Term { return error.Unexpected; } }.f,
    .childKill = struct { fn f(_: ?*anyopaque, _: *std.process.Child) void {} }.f,
    .progressParentFile = struct { fn f(_: ?*anyopaque) std.Progress.ParentFileError!File { return error.UnsupportedOperation; } }.f,
    .inheritParentDir = struct { fn f(_: ?*anyopaque, h: Dir.Handle) Io.InheritParentHandleError!Dir { return .{ .handle = h }; } }.f,
    .inheritParentFile = struct { fn f(_: ?*anyopaque, h: File.Handle, fl: File.Flags) Io.InheritParentHandleError!File { return .{ .handle = h, .flags = fl }; } }.f,
    .now = nowFn,
    .clockResolution = struct { fn f(_: ?*anyopaque, _: Io.Clock) Io.Clock.ResolutionError!Io.Duration { return .{ .nanoseconds = 1 }; } }.f,
    .sleep = sleepFn,
    .random = randomFn,
    .randomSecure = randomSecureFn,
    .netListenIp = struct { fn f(_: ?*anyopaque, _: *const Io.net.IpAddress, _: Io.net.IpAddress.ListenOptions) Io.net.IpAddress.ListenError!Io.net.Socket { return error.Unexpected; } }.f,
    .netAccept = struct { fn f(_: ?*anyopaque, _: Io.net.Socket.Handle, _: Io.net.Server.AcceptOptions) Io.net.Server.AcceptError!Io.net.Socket { return error.Unexpected; } }.f,
    .netBindIp = struct { fn f(_: ?*anyopaque, _: *const Io.net.IpAddress, _: Io.net.IpAddress.BindOptions) Io.net.IpAddress.BindError!Io.net.Socket { return error.Unexpected; } }.f,
    .netConnectIp = struct { fn f(_: ?*anyopaque, _: *const Io.net.IpAddress, _: Io.net.IpAddress.ConnectOptions) Io.net.IpAddress.ConnectError!Io.net.Socket { return error.Unexpected; } }.f,
    .netListenUnix = struct { fn f(_: ?*anyopaque, _: *const Io.net.UnixAddress, _: Io.net.UnixAddress.ListenOptions) Io.net.UnixAddress.ListenError!Io.net.Socket.Handle { return error.Unexpected; } }.f,
    .netConnectUnix = struct { fn f(_: ?*anyopaque, _: *const Io.net.UnixAddress) Io.net.UnixAddress.ConnectError!Io.net.Socket.Handle { return error.Unexpected; } }.f,
    .netSocketCreatePair = struct { fn f(_: ?*anyopaque, _: Io.net.Socket.CreatePairOptions) Io.net.Socket.CreatePairError![2]Io.net.Socket { return error.Unexpected; } }.f,
    .netWriteFile = struct { fn f(_: ?*anyopaque, _: Io.net.Socket.Handle, _: []const u8, _: *Io.File.Reader, _: Io.Limit) Io.net.Stream.Writer.WriteFileError!usize { return error.Unexpected; } }.f,
    .netClose = struct { fn f(_: ?*anyopaque, _: []const Io.net.Socket) void {} }.f,
    .netShutdown = struct { fn f(_: ?*anyopaque, _: Io.net.Socket.Handle, _: Io.net.ShutdownHow) Io.net.ShutdownError!void { return error.Unexpected; } }.f,
    .netInterfaceNameResolve = struct { fn f(_: ?*anyopaque, _: *const Io.net.Interface.Name) Io.net.Interface.Name.ResolveError!Io.net.Interface { return error.Unexpected; } }.f,
    .netInterfaceName = struct { fn f(_: ?*anyopaque, _: Io.net.Interface) Io.net.Interface.NameError!Io.net.Interface.Name { return error.Unexpected; } }.f,
    .netLookup = struct { fn f(_: ?*anyopaque, _: Io.net.HostName, _: *Io.Queue(Io.net.HostName.LookupResult), _: Io.net.HostName.LookupOptions) Io.net.HostName.LookupError!void { return error.Unexpected; } }.f,
};
