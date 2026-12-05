/* SPDX-License-Identifier: Apache-2.0
 * Thin C++ Codec2/HIDL front over the Rust codec2 core (nv_c2_core.h).
 * Only the Android C++ C2ComponentStore / C2Component / SimpleC2Interface
 * adapters live here; capabilities, decoder state, buffer layout validation,
 * parameter policy, and status mapping live in Rust (codec2 / codec2-logic).
 */
#ifndef NVC2_C2_COMPONENT_H
#define NVC2_C2_COMPONENT_H

#include <C2Component.h>
#include <C2Config.h>
#include <cutils/native_handle.h>
#include <util/C2InterfaceHelper.h>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "nv_c2_core.h"

namespace nvc2 {

class Intf;

/* System property that routes decoding to this store or to the image's software codecs. */
inline constexpr char kRouteProp[] = "persist.waydroid.nvidia_video_decode";
bool decode_routed_here();

class Store : public C2ComponentStore {
public:
    /* Opens the Rust NvC2Store. Returns nullptr only on fatal open/ABI/caps errors (*error set);
     * a GPU without supported NVDEC decoders still returns a Store with codec_count == 0 so
     * verifyXml() can validate the no-decoder media_codecs_c2.xml listing. */
    static std::shared_ptr<Store> Open(std::string *error, NvC2StoreInfo *info);
    ~Store() override;

    int verifyXml(const char *xml_path, std::string *message) const;
    size_t codecCount() const { return nv_c2_store_count(mStore); }

    C2String getName() const override { return "nvprolapse"; }
    c2_status_t createComponent(C2String name, std::shared_ptr<C2Component> *const component) override;
    c2_status_t createInterface(C2String name, std::shared_ptr<C2ComponentInterface> *const interface) override;
    std::vector<std::shared_ptr<const C2Component::Traits>> listComponents() override;
    c2_status_t copyBuffer(std::shared_ptr<C2GraphicBuffer>, std::shared_ptr<C2GraphicBuffer>) override
    {
        return C2_OMITTED;
    }
    c2_status_t query_sm(const std::vector<C2Param *> &stackParams,
                         const std::vector<C2Param::Index> &heapParamIndices,
                         std::vector<std::unique_ptr<C2Param>> *const heapParams) const override;
    c2_status_t config_sm(const std::vector<C2Param *> &params,
                          std::vector<std::unique_ptr<C2SettingResult>> *const failures) override;
    std::shared_ptr<C2ParamReflector> getParamReflector() const override { return mReflector; }
    c2_status_t querySupportedParams_nb(std::vector<std::shared_ptr<C2ParamDescriptor>> *const params) const override;
    c2_status_t querySupportedValues_sm(std::vector<C2FieldSupportedValuesQuery> &fields) const override;

private:
    Store() = default;
    bool find(const C2String &name, NvC2CodecEntry *out) const;

    NvC2Store *mStore = nullptr;
    std::shared_ptr<C2ReflectorHelper> mReflector;
    std::atomic<c2_node_id_t> mNextId{1};
};

class Component : public C2Component, public std::enable_shared_from_this<Component> {
public:
    Component(NvVideoDevice *dev, const NvC2CodecEntry &entry, c2_node_id_t id,
              const std::shared_ptr<C2ReflectorHelper> &reflector);
    ~Component() override;

    c2_status_t setListener_vb(const std::shared_ptr<Listener> &listener, c2_blocking_t mayBlock) override;
    c2_status_t queue_nb(std::list<std::unique_ptr<C2Work>> *const items) override;
    c2_status_t announce_nb(const std::vector<C2WorkOutline> &) override { return C2_OMITTED; }
    c2_status_t flush_sm(flush_mode_t mode, std::list<std::unique_ptr<C2Work>> *const flushedWork) override;
    c2_status_t drain_nb(drain_mode_t mode) override;
    c2_status_t start() override;
    c2_status_t stop() override;
    c2_status_t reset() override;
    c2_status_t release() override;
    std::shared_ptr<C2ComponentInterface> intf() override;

private:
    static int poolFetch(void *user_data, uint32_t width, uint32_t height, uint32_t format, NvC2OutputBuffer *out);
    static void poolDiscard(void *user_data, const NvC2OutputBuffer *buf);
    NvC2PoolCallbacks poolCallbacks();

    void loop();
    bool process(std::unique_ptr<C2Work> &work, std::unique_lock<std::mutex> &lk);
    void deliver(const NvC2Output *outs, size_t count, std::list<std::unique_ptr<C2Work>> *done);
    void notify(std::list<std::unique_ptr<C2Work>> &done, std::unique_lock<std::mutex> &lk);
    bool ensureDecoder();
    void fatal(c2_status_t status, const char *why);
    void dropBlock(uint64_t cookie);

    NvVideoDevice *mDevice;
    NvC2CodecEntry mEntry;
    std::shared_ptr<Intf> mIntf;

    std::mutex mLock;
    std::condition_variable mCv;
    std::thread mThread;
    bool mRunning = false, mQuit = false, mError = false;
    c2_status_t mErrorStatus = C2_OK;
    std::shared_ptr<Listener> mListener;
    std::deque<std::unique_ptr<C2Work>> mQueue;
    std::map<uint64_t, std::unique_ptr<C2Work>> mPending;
    NvC2Decoder *mDecoder = nullptr;
    std::vector<uint8_t> mCsd;
    std::shared_ptr<C2BlockPool> mOutputPool;
    std::map<uint64_t, std::shared_ptr<C2GraphicBlock>> mBlocks;
    std::map<uint64_t, native_handle_t *> mHandles;
    uint64_t mNextCookie = 1;
    bool mHasHdr = false;
    NvC2HdrStatic mHdr{};
};

} // namespace nvc2

#endif
