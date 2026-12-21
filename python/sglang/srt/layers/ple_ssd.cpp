// Experimental Linux host side of a CUDA graph PLE gather. No CUDA calls here.
// One reader per TP worker. Only one thread mutates the row cache at a time.
#include <fcntl.h>
#include <linux/aio_abi.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <vector>

namespace {
using Keys = std::vector<int64_t>;
using Row = std::array<unsigned char, 256>;
constexpr int depth = 128;

struct Node {
  int key, prev, next;
};

struct Table {
  int fd;
  int64_t start;
};

struct Reader {
  int first, end, shard_rows, capacity, used = 0;
  std::vector<Table> files;
  std::vector<int> index;
  std::unique_ptr<Node[]> nodes;
  std::unique_ptr<Row[]> values;
  aio_context_t ctx = 0;
  alignas(4096) unsigned char scratch[depth][8192];
  iocb requests[depth]{};
  iocb* list[depth];
  int queued = 0;

  std::mutex lock;
  std::deque<std::pair<Keys, Keys>> hints;
  std::future<void> pending;
  Keys predicted;
  std::vector<Row> ahead;
  long hits = 0, attempts = 0, reads = 0;

  Reader(int lo, int hi, int rows, int cap)
      : first(lo), end(hi), shard_rows(rows), capacity(cap), index(hi - lo),
        nodes(new Node[cap + 1]), values(new Row[cap + 1]) {
    nodes[0] = {};
  }

  ~Reader() {
    if (pending.valid()) pending.wait();
    if (ctx) syscall(SYS_io_destroy, ctx);
    for (auto file : files) close(file.fd);
  }

  // A failed asynchronous read must never turn into a valid embedding.
  [[noreturn]] static void fail(const char* msg, int err) {
    fprintf(stderr, "PLE SSD %s: %s\n", msg, strerror(err));
    std::abort();
  }

  void flush() {
    int done = 0;
    while (done < queued) {
      long n = syscall(SYS_io_submit, ctx, queued - done, list + done);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) fail("submit", n ? errno : EIO);
      done += n;
    }
    io_event events[depth];
    done = 0;
    while (done < queued) {
      int n = syscall(SYS_io_getevents, ctx, 1, queued - done, events + done, nullptr);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) fail("wait", n ? errno : EIO);
      done += n;
    }
    for (int j = 0; j < queued; ++j) {
      auto& e = events[j];
      auto* req = reinterpret_cast<iocb*>(e.obj);
      int offset = e.data % 4096;
      if (e.res < offset + 256) fail("short read", e.res < 0 ? -e.res : EIO);
      memcpy(values[e.data / 4096].data(),
             reinterpret_cast<char*>(req->aio_buf) + offset, 256);
    }
    queued = 0;
  }

  void fetch(int key, int slot) {
    auto file = files.at(key / shard_rows);
    int64_t pos = file.start + (key % shard_rows) * 256L;
    auto& req = requests[queued];
    list[queued] = &req;
    req.aio_fildes = file.fd;
    req.aio_lio_opcode = IOCB_CMD_PREAD;
    req.aio_buf = reinterpret_cast<uintptr_t>(scratch[queued]);
    req.aio_offset = pos & ~4095L;
    req.aio_data = slot * 4096L + pos % 4096;
    req.aio_nbytes = pos % 4096 + 256 > 4096 ? 8192 : 4096;
    ++reads;
    if (++queued == depth) flush();
  }

  int touch(int key) {
    int& slot = index[key - first];
    bool fresh = !slot && used < capacity;
    if (!slot) {
      slot = fresh ? ++used : nodes[0].prev;
      if (!fresh) index[nodes[slot].key - first] = 0;
      nodes[slot].key = key;
      fetch(key, slot);
    }
    auto& n = nodes[slot];
    if (!fresh) {
      nodes[n.prev].next = n.next;
      nodes[n.next].prev = n.prev;
    }
    n.prev = 0;
    n.next = nodes[0].next;
    nodes[n.next].prev = slot;
    nodes[0].next = slot;
    return slot;
  }

  void gather(const int64_t* ids, Row* out, int count) {
    // Bound each wave so no pending row can be evicted before the copy.
    std::vector<int> slots(std::min(count, capacity));
    for (int i = 0; i < count;) {
      int n = std::min(count - i, capacity);
      for (int j = 0; j < n; ++j) {
        int64_t key = ids[i + j];
        slots[j] = key >= first && key < end ? touch(key) : 0;
      }
      if (queued) flush();
      for (int j = 0; j < n; ++j) {
        if (slots[j]) out[i + j] = values[slots[j]];
        else out[i + j].fill(0);
      }
      i += n;
    }
  }

  void consume(const int64_t* ids, Row* out, int count) {
    auto matches = [&](const Keys& keys) {
      return keys.size() == size_t(count) && std::equal(keys.begin(), keys.end(), ids);
    };
    if (pending.valid()) pending.get();
    if (matches(predicted)) {
      std::copy(ahead.begin(), ahead.end(), out);
      ++hits;
    } else {
      gather(ids, out, count);
    }
    predicted.clear();
    if (count < 256) return;
    {
      std::lock_guard<std::mutex> guard(lock);
      for (auto it = hints.begin(); it != hints.end(); ++it) {
        if (matches(it->first)) {
          predicted = std::move(it->second);
          hints.erase(hints.begin(), it + 1);
          break;
        }
      }
    }
    if (!predicted.empty()) {
      if (++attempts % 16 == 0)
        fprintf(stderr, "PLE SSD lookahead hits=%ld completed=%ld reads=%ld\n",
                hits, attempts - 1, reads);
      ahead.resize(predicted.size());
      pending = std::async(std::launch::async, [this] {
        gather(predicted.data(), ahead.data(), predicted.size());
      });
    }
  }
};

struct Call {
  Reader* reader;
  int64_t* ids;
  Row* out;
  int count;
};
}  // namespace

extern "C" Reader* create_reader(int first, int end, int rows, int capacity) {
  try {
    auto r = std::make_unique<Reader>(first, end, rows, capacity);
    if (syscall(SYS_io_setup, depth, &r->ctx)) return nullptr;
    return r.release();
  } catch (...) {
    return nullptr;
  }
}

extern "C" int add_shard(Reader* r, const char* path, int64_t start) {
  int fd = open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
  if (fd < 0) return errno;
  r->files.push_back({fd, start});
  return 0;
}

extern "C" void hint(Reader* r, int64_t* cur, int n, int64_t* next, int m) {
  std::lock_guard<std::mutex> guard(r->lock);
  if (r->hints.size() >= 4) r->hints.pop_front();
  r->hints.emplace_back(Keys(cur, cur + n), Keys(next, next + m));
}

extern "C" void run_gather(Call* call) {
  call->reader->consume(call->ids, call->out, call->count);
}

extern "C" void destroy_reader(Reader* r) { delete r; }
