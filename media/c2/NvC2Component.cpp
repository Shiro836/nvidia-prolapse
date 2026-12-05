/* SPDX-License-Identifier: Apache-2.0
 * Thin C++ Codec2 adapter over the Rust codec2 boundary (nv_c2_core.h).
 * Android's C2ComponentStore, C2Component, SimpleC2Interface, and C2BlockPool
 * interfaces are C++-only; all capability, parameter, buffer-layout, decoder,
 * color/HDR, fence-wait, route-policy, and status-mapping logic lives in Rust.
 */
#define LOG_TAG "nvc2"
#include "NvC2Component.h"

#include <C2AllocatorGralloc.h>
#include <C2PlatformSupport.h>
#include <SimpleC2Interface.h>
#include <cros_gralloc_handle.h>
#include <log/log.h>
#include <system/graphics.h>

#include <cerrno>
#include <cstdio>
#include <sys/system_properties.h>
#include <unistd.h>

#include "nv_video.h"

namespace nvc2 {

using namespace ::android;

/* Pin Rust-side AOSP constants against the real Android 13 headers at compile time. */
static_assert(NVC2_C2_OK == C2_OK);
static_assert(NVC2_C2_BAD_STATE == C2_BAD_STATE);
static_assert(NVC2_C2_NOT_FOUND == C2_NOT_FOUND);
static_assert(NVC2_C2_BAD_INDEX == C2_BAD_INDEX);
static_assert(NVC2_C2_BLOCKING == C2_BLOCKING);
static_assert(NVC2_C2_NO_MEMORY == C2_NO_MEMORY);
static_assert(NVC2_C2_CORRUPTED == C2_CORRUPTED);
static_assert(NVC2_C2_BAD_VALUE == C2_BAD_VALUE);
static_assert(NVC2_C2_OMITTED == C2_OMITTED);
static_assert(NVC2_C2_TIMED_OUT == C2_TIMED_OUT);

/* ------------------------------------------------------------------ interface */

class IntfImpl : public SimpleInterface<void>::BaseParams {
public:
    IntfImpl(const std::shared_ptr<C2ReflectorHelper> &helper, const NvC2CodecEntry &e)
        : SimpleInterface<void>::BaseParams(helper, e.name, C2Component::KIND_DECODER, C2Component::DOMAIN_VIDEO,
                                            e.mime)
    {
        noPrivateBuffers();
        noInputReferences();
        noOutputReferences();
        noInputLatency();
        noTimeStretch();

        addParameter(DefineParam(mActualOutputDelay, C2_PARAMKEY_OUTPUT_DELAY)
                         .withDefault(new C2PortActualDelayTuning::output(e.actual_output_delay))
                         .withFields({C2F(mActualOutputDelay, value).inRange(0, 16)})
                         .withSetter(Setter<decltype(*mActualOutputDelay)>::StrictValueWithNoDeps)
                         .build());

        addParameter(DefineParam(mAttrib, C2_PARAMKEY_COMPONENT_ATTRIBUTES)
                         .withConstValue(new C2ComponentAttributesSetting(C2Component::ATTRIB_IS_TEMPORAL))
                         .build());

        const uint32_t minw = e.caps.min_even_width, minh = e.caps.min_even_height;
        const uint32_t maxw = e.caps.max_even_width, maxh = e.caps.max_even_height;
        addParameter(DefineParam(mSize, C2_PARAMKEY_PICTURE_SIZE)
                         .withDefault(new C2StreamPictureSizeInfo::output(0u, 320, 240))
                         .withFields({C2F(mSize, width).inRange(minw, maxw, 2),
                                      C2F(mSize, height).inRange(minh, maxh, 2)})
                         .withSetter(SizeSetter)
                         .build());
        addParameter(DefineParam(mMaxSize, C2_PARAMKEY_MAX_PICTURE_SIZE)
                         .withDefault(new C2StreamMaxPictureSizeTuning::output(0u, 320, 240))
                         .withFields({C2F(mMaxSize, width).inRange(minw, maxw, 2),
                                      C2F(mMaxSize, height).inRange(minh, maxh, 2)})
                         .withSetter(MaxPictureSizeSetter, mSize)
                         .build());
        addParameter(DefineParam(mMaxInputSize, C2_PARAMKEY_INPUT_MAX_BUFFER_SIZE)
                         .withDefault(new C2StreamMaxBufferSizeInfo::input(0u, NVC2_MIN_INPUT_BUFFER_SIZE))
                         .withFields({C2F(mMaxInputSize, value).any()})
                         .calculatedAs(MaxInputSizeSetter, mMaxSize)
                         .build());

        NvC2ProfileLevelList pl{};
        nv_c2_profiles_and_levels(&e.caps, &pl);
        std::vector<uint32_t> profiles(pl.profiles, pl.profiles + pl.profile_count);
        std::vector<uint32_t> levels(pl.levels, pl.levels + pl.level_count);
        addParameter(DefineParam(mProfileLevel, C2_PARAMKEY_PROFILE_LEVEL)
                         .withDefault(new C2StreamProfileLevelInfo::input(0u, (C2Config::profile_t)pl.default_profile,
                                                                          (C2Config::level_t)pl.default_level))
                         .withFields({C2F(mProfileLevel, profile).oneOf(profiles),
                                      C2F(mProfileLevel, level).oneOf(levels)})
                         .withSetter(ProfileLevelSetter)
                         .build());

        std::shared_ptr<C2StreamColorInfo::output> colorInfo = C2StreamColorInfo::output::AllocShared(
            {C2ChromaOffsetStruct::ITU_YUV_420_0()}, 0u, 8u, C2Color::YUV_420);
        helper->addStructDescriptors<C2ChromaOffsetStruct>();
        addParameter(DefineParam(mColorInfo, C2_PARAMKEY_CODED_COLOR_INFO).withConstValue(colorInfo).build());

        addParameter(DefineParam(mDefaultColorAspects, C2_PARAMKEY_DEFAULT_COLOR_ASPECTS)
                         .withDefault(new C2StreamColorAspectsTuning::output(
                             0u, C2Color::RANGE_UNSPECIFIED, C2Color::PRIMARIES_UNSPECIFIED,
                             C2Color::TRANSFER_UNSPECIFIED, C2Color::MATRIX_UNSPECIFIED))
                         .withFields({C2F(mDefaultColorAspects, range)
                                          .inRange(C2Color::RANGE_UNSPECIFIED, C2Color::RANGE_OTHER),
                                      C2F(mDefaultColorAspects, primaries)
                                          .inRange(C2Color::PRIMARIES_UNSPECIFIED, C2Color::PRIMARIES_OTHER),
                                      C2F(mDefaultColorAspects, transfer)
                                          .inRange(C2Color::TRANSFER_UNSPECIFIED, C2Color::TRANSFER_OTHER),
                                      C2F(mDefaultColorAspects, matrix)
                                          .inRange(C2Color::MATRIX_UNSPECIFIED, C2Color::MATRIX_OTHER)})
                         .withSetter(DefaultColorAspectsSetter)
                         .build());

        helper->addStructDescriptors<C2MasteringDisplayColorVolumeStruct, C2ColorXyStruct>();
        addParameter(DefineParam(mHdrStaticInfo, C2_PARAMKEY_HDR_STATIC_INFO)
                         .withDefault(new C2StreamHdrStaticInfo::output(0u))
                         .withFields({C2F(mHdrStaticInfo, mastering.red.x).any()})
                         .withSetter(HdrStaticInfoSetter)
                         .build());

        NvC2PixelFormatList pf{};
        nv_c2_pixel_formats(&e.caps, &pf);
        std::vector<uint32_t> pixelFormats(pf.formats, pf.formats + pf.count);
        addParameter(DefineParam(mPixelFormat, C2_PARAMKEY_PIXEL_FORMAT)
                         .withDefault(new C2StreamPixelFormatInfo::output(0u, HAL_PIXEL_FORMAT_YCBCR_420_888))
                         .withFields({C2F(mPixelFormat, value).oneOf(pixelFormats)})
                         .withSetter((Setter<decltype(*mPixelFormat)>::StrictValueWithNoDeps))
                         .build());
    }

    static C2R SizeSetter(bool, const C2P<C2StreamPictureSizeInfo::output> &oldMe,
                          C2P<C2StreamPictureSizeInfo::output> &me)
    {
        C2R res = C2R::Ok();
        if (!me.F(me.v.width).supportsAtAll(me.v.width)) {
            res = res.plus(C2SettingResultBuilder::BadValue(me.F(me.v.width)));
            me.set().width = oldMe.v.width;
        }
        if (!me.F(me.v.height).supportsAtAll(me.v.height)) {
            res = res.plus(C2SettingResultBuilder::BadValue(me.F(me.v.height)));
            me.set().height = oldMe.v.height;
        }
        return res;
    }
    static C2R MaxPictureSizeSetter(bool, C2P<C2StreamMaxPictureSizeTuning::output> &me,
                                    const C2P<C2StreamPictureSizeInfo::output> &size)
    {
        me.set().width = c2_max(me.v.width, size.v.width);
        me.set().height = c2_max(me.v.height, size.v.height);
        C2R res = C2R::Ok();
        if (!me.F(me.v.width).supportsAtAll(me.v.width))
            res = res.plus(C2SettingResultBuilder::BadValue(me.F(me.v.width)));
        if (!me.F(me.v.height).supportsAtAll(me.v.height))
            res = res.plus(C2SettingResultBuilder::BadValue(me.F(me.v.height)));
        return res;
    }
    static C2R MaxInputSizeSetter(bool, C2P<C2StreamMaxBufferSizeInfo::input> &me,
                                  const C2P<C2StreamMaxPictureSizeTuning::output> &maxSize)
    {
        me.set().value = nv_c2_max_input_size(maxSize.v.width, maxSize.v.height);
        return C2R::Ok();
    }
    static C2R DefaultColorAspectsSetter(bool, C2P<C2StreamColorAspectsTuning::output> &me)
    {
        const NvC2ColorAspects clamped = nv_c2_clamp_color_aspects(
            {me.v.range, me.v.primaries, me.v.transfer, me.v.matrix});
        me.set().range = (C2Color::range_t)clamped.range;
        me.set().primaries = (C2Color::primaries_t)clamped.primaries;
        me.set().transfer = (C2Color::transfer_t)clamped.transfer;
        me.set().matrix = (C2Color::matrix_t)clamped.matrix;
        return C2R::Ok();
    }
    static C2R ProfileLevelSetter(bool, C2P<C2StreamProfileLevelInfo::input> &) { return C2R::Ok(); }
    static C2R HdrStaticInfoSetter(bool, C2P<C2StreamHdrStaticInfo::output> &) { return C2R::Ok(); }

    uint32_t bitDepthHint() const { return nv_c2_bit_depth_hint(mProfileLevel->profile, mPixelFormat->value); }
    void initialMaxSize(uint32_t *w, uint32_t *h) const
    {
        nv_c2_initial_max_size(mMaxSize->width, mMaxSize->height, mSize->width, mSize->height, w, h);
    }

private:
    std::shared_ptr<C2StreamPictureSizeInfo::output> mSize;
    std::shared_ptr<C2StreamMaxPictureSizeTuning::output> mMaxSize;
    std::shared_ptr<C2StreamMaxBufferSizeInfo::input> mMaxInputSize;
    std::shared_ptr<C2StreamProfileLevelInfo::input> mProfileLevel;
    std::shared_ptr<C2StreamColorInfo::output> mColorInfo;
    std::shared_ptr<C2StreamColorAspectsTuning::output> mDefaultColorAspects;
    std::shared_ptr<C2StreamHdrStaticInfo::output> mHdrStaticInfo;
    std::shared_ptr<C2StreamPixelFormatInfo::output> mPixelFormat;
    std::shared_ptr<C2ComponentAttributesSetting> mAttrib;
};

class Intf : public SimpleC2Interface<IntfImpl> {
public:
    Intf(const char *name, c2_node_id_t id, const std::shared_ptr<IntfImpl> &impl)
        : SimpleC2Interface<IntfImpl>(name, id, impl), mImpl(impl)
    {
    }
    const std::shared_ptr<IntfImpl> mImpl;
};

/* ------------------------------------------------------------------ output pool */

int Component::poolFetch(void *user_data, uint32_t width, uint32_t height, uint32_t format, NvC2OutputBuffer *out)
{
    auto *c = static_cast<Component *>(user_data);
    const bool cpu_client = c->mOutputPool->getAllocatorId() == C2PlatformAllocatorStore::GRALLOC;
    NvC2BlockFetchParams fp{};
    if (!nv_c2_fetch_block_params(width, height, format, cpu_client, &fp))
        return -EINVAL;

    C2MemoryUsage usage = C2AndroidMemoryUsage::FromGrallocUsage(NVC2_GRALLOC_USAGE_VIDEO_DECODER);
    if (fp.cpu_read)
        usage.expected |= C2MemoryUsage::CPU_READ;
    std::shared_ptr<C2GraphicBlock> block;
    c2_status_t err = c->mOutputPool->fetchGraphicBlock(fp.block_width, fp.block_height, fp.hal_format, usage, &block);
    if (err != C2_OK) {
        if (err != C2_BLOCKING && err != C2_TIMED_OUT)
            ALOGE("fetchGraphicBlock(%ux%u, format 0x%x) failed: %d", fp.block_width, height, fp.hal_format, err);
        return nv_c2_pool_errno_for_c2_status(err);
    }
    native_handle_t *nh = UnwrapNativeCodec2GrallocHandle(block->handle());
    if (!nh) {
        ALOGE("output block has no gralloc handle");
        return -EINVAL;
    }
    const auto *h = reinterpret_cast<const cros_gralloc_handle *>(nh);
    NvC2GrallocHandle gh{};
    gh.magic = h->magic;
    gh.num_fds = nh->numFds > 0 ? (uint32_t)nh->numFds : 0u;
    gh.num_planes = h->num_planes;
    gh.width = h->width;
    gh.height = h->height;
    gh.fds[0] = nh->numFds > 0 ? h->fds[0] : -1;
    gh.fds[1] = nh->numFds > 1 ? h->fds[1] : -1;
    gh.strides[0] = h->strides[0];
    gh.strides[1] = h->strides[1];
    gh.offsets[0] = h->offsets[0];
    gh.offsets[1] = h->offsets[1];
    gh.format_modifier = h->format_modifier;
    gh.total_size = h->total_size;

    char err_msg[256] = "";
    if (!nv_c2_validate_gralloc_target(&gh, format, fp.is_yv12, &out->target, err_msg, sizeof(err_msg))) {
        ALOGE("%s", err_msg);
        /* UnwrapNativeCodec2GrallocHandle copies fds without dup; free only the handle struct. */
        native_handle_delete(nh);
        return -EINVAL;
    }
    out->cookie = c->mNextCookie++;
    c->mBlocks[out->cookie] = block;
    c->mHandles[out->cookie] = nh;
    return 0;
}

void Component::poolDiscard(void *user_data, const NvC2OutputBuffer *buf)
{
    static_cast<Component *>(user_data)->dropBlock(buf->cookie);
}

NvC2PoolCallbacks Component::poolCallbacks()
{
    return NvC2PoolCallbacks{this, &Component::poolFetch, &Component::poolDiscard};
}

void Component::dropBlock(uint64_t cookie)
{
    mBlocks.erase(cookie);
    auto it = mHandles.find(cookie);
    if (it != mHandles.end()) {
        native_handle_delete(it->second);
        mHandles.erase(it);
    }
}

/* ------------------------------------------------------------------ component */

Component::Component(NvVideoDevice *dev, const NvC2CodecEntry &entry, c2_node_id_t id,
                     const std::shared_ptr<C2ReflectorHelper> &reflector)
    : mDevice(dev), mEntry(entry),
      mIntf(std::make_shared<Intf>(entry.name, id, std::make_shared<IntfImpl>(reflector, entry)))
{
}

Component::~Component() { release(); }

std::shared_ptr<C2ComponentInterface> Component::intf() { return mIntf; }

c2_status_t Component::setListener_vb(const std::shared_ptr<Listener> &listener, c2_blocking_t)
{
    std::lock_guard<std::mutex> lk(mLock);
    if (mRunning && listener)
        return C2_BAD_STATE;
    mListener = listener;
    return C2_OK;
}

c2_status_t Component::start()
{
    std::lock_guard<std::mutex> lk(mLock);
    if (mRunning)
        return C2_BAD_STATE;
    mQuit = false;
    mError = false;
    mErrorStatus = C2_OK;
    mRunning = true;
    mThread = std::thread(&Component::loop, this);
    return C2_OK;
}

c2_status_t Component::stop()
{
    {
        std::lock_guard<std::mutex> lk(mLock);
        if (!mRunning)
            return C2_OK;
        mQuit = true;
    }
    mCv.notify_all();
    if (mThread.joinable())
        mThread.join();
    std::lock_guard<std::mutex> lk(mLock);
    mRunning = false;
    mQueue.clear();
    mPending.clear();
    nv_c2_decoder_destroy(mDecoder);
    mDecoder = nullptr;
    mCsd.clear();
    while (!mHandles.empty())
        dropBlock(mHandles.begin()->first);
    mBlocks.clear();
    mOutputPool.reset();
    return C2_OK;
}

c2_status_t Component::reset()
{
    stop();
    std::lock_guard<std::mutex> lk(mLock);
    mListener.reset();
    return C2_OK;
}

c2_status_t Component::release() { return reset(); }

c2_status_t Component::queue_nb(std::list<std::unique_ptr<C2Work>> *const items)
{
    {
        std::lock_guard<std::mutex> lk(mLock);
        if (!mRunning)
            return C2_BAD_STATE;
        while (!items->empty()) {
            mQueue.push_back(std::move(items->front()));
            items->pop_front();
        }
    }
    mCv.notify_all();
    return C2_OK;
}

c2_status_t Component::drain_nb(drain_mode_t) { return C2_OMITTED; }

c2_status_t Component::flush_sm(flush_mode_t, std::list<std::unique_ptr<C2Work>> *const flushedWork)
{
    std::lock_guard<std::mutex> lk(mLock);
    while (!mQueue.empty()) {
        flushedWork->push_back(std::move(mQueue.front()));
        mQueue.pop_front();
    }
    if (mDecoder) {
        const NvC2Output *outs = nullptr;
        size_t count = 0;
        if (nv_c2_decoder_flush(mDecoder, &outs, &count) != NVC2_STATUS_OK)
            fatal((c2_status_t)nv_c2_decoder_fatal_c2_status(mDecoder), nv_c2_decoder_last_error(mDecoder));
        for (size_t i = 0; i < count; i++) {
            auto it = mPending.find(outs[i].index);
            if (it != mPending.end()) {
                flushedWork->push_back(std::move(it->second));
                mPending.erase(it);
            }
        }
    }
    for (auto &p : mPending)
        flushedWork->push_back(std::move(p.second));
    mPending.clear();
    return C2_OK;
}

void Component::fatal(c2_status_t status, const char *why)
{
    ALOGE("%s: %s", mEntry.name, why ? why : "");
    mError = true;
    mErrorStatus = status;
}

bool Component::ensureDecoder()
{
    if (mDecoder)
        return true;
    NvC2DecoderConfig cfg{};
    cfg.codec = mEntry.codec;
    mIntf->mImpl->initialMaxSize(&cfg.max_width, &cfg.max_height);
    cfg.bit_depth = mIntf->mImpl->bitDepthHint();
    cfg.extra_output_slots = 0;
    if (mEntry.uses_csd_at_create && !mCsd.empty()) {
        cfg.codec_config = mCsd.data();
        cfg.codec_config_len = mCsd.size();
    }
    int32_t c2_st = NVC2_C2_CORRUPTED;
    char err[512] = "";
    mDecoder = nv_c2_decoder_create(mDevice, &cfg, &c2_st, err, sizeof(err));
    if (!mDecoder) {
        fatal((c2_status_t)c2_st, err);
        return false;
    }
    return true;
}

void Component::deliver(const NvC2Output *outs, size_t count, std::list<std::unique_ptr<C2Work>> *done)
{
    for (size_t i = 0; i < count; i++) {
        const NvC2Output &o = outs[i];
        auto it = mPending.find(o.index);
        if (it == mPending.end()) {
            ALOGE("%s: output for unknown frame index %llu", mEntry.name, (unsigned long long)o.index);
            if (o.release_fence >= 0)
                close(o.release_fence);
            continue;
        }
        std::unique_ptr<C2Work> work = std::move(it->second);
        mPending.erase(it);
        auto &wl = work->worklets.front();
        wl->output.flags = C2FrameData::flags_t(0);
        wl->output.buffers.clear();
        wl->output.ordinal = work->input.ordinal;
        work->result = C2_OK;
        work->workletsProcessed = 1u;
        if (!o.empty) {
            if (nv_c2_wait_fence(o.release_fence, NVC2_COPY_FENCE_TIMEOUT_MS) != 0) {
                char msg[96];
                snprintf(msg, sizeof(msg), "copy-out fence did not signal within %d ms", NVC2_COPY_FENCE_TIMEOUT_MS);
                fatal(C2_CORRUPTED, msg);
                work->result = C2_CORRUPTED;
            }
            auto bit = mBlocks.find(o.buffer.cookie);
            if (bit != mBlocks.end() && work->result == C2_OK) {
                const C2Rect crop(o.picture.crop_width, o.picture.crop_height);
                std::shared_ptr<C2Buffer> buf = C2Buffer::CreateGraphicBuffer(bit->second->share(crop, C2Fence()));
                const NvC2ColorAspects ca = nv_c2_map_color_aspects(
                    o.picture.full_range, o.picture.color_primaries, o.picture.transfer, o.picture.matrix);
                buf->setInfo(std::make_shared<C2StreamColorAspectsInfo::output>(
                    0u, (C2Color::range_t)ca.range, (C2Color::primaries_t)ca.primaries,
                    (C2Color::transfer_t)ca.transfer, (C2Color::matrix_t)ca.matrix));
                const NvC2HdrStatic h = nv_c2_hdr_static(mEntry.codec, &o.hdr);
                if (h.present) {
                    auto info = std::make_shared<C2StreamHdrStaticInfo::output>(0u);
                    info->mastering.red = {h.red[0], h.red[1]};
                    info->mastering.green = {h.green[0], h.green[1]};
                    info->mastering.blue = {h.blue[0], h.blue[1]};
                    info->mastering.white = {h.white[0], h.white[1]};
                    info->mastering.maxLuminance = h.max_luminance;
                    info->mastering.minLuminance = h.min_luminance;
                    info->maxCll = h.max_cll;
                    info->maxFall = h.max_fall;
                    buf->setInfo(info);
                    if (!mHasHdr || !nv_c2_hdr_static_equal(&mHdr, &h)) {
                        std::vector<std::unique_ptr<C2SettingResult>> failures;
                        if (mIntf->mImpl->config({info.get()}, C2_MAY_BLOCK, &failures) == C2_OK) {
                            wl->output.configUpdate.push_back(C2Param::Copy(*info));
                            mHdr = h;
                            mHasHdr = true;
                        } else {
                            ALOGE("%s: HDR static info config failed", mEntry.name);
                        }
                    }
                }
                wl->output.buffers.push_back(buf);
                if (o.size_changed)
                    wl->output.configUpdate.push_back(C2Param::Copy(
                        C2StreamPictureSizeInfo::output(0u, o.picture.crop_width, o.picture.crop_height)));
            }
            dropBlock(o.buffer.cookie);
        }
        if (o.corrupt)
            ALOGW("%s: frame %llu not decodable (%s); returned without a picture", mEntry.name,
                  (unsigned long long)o.index, nv_video_last_error());
        if (o.eos)
            wl->output.flags = C2FrameData::FLAG_END_OF_STREAM;
        done->push_back(std::move(work));
    }
}

void Component::notify(std::list<std::unique_ptr<C2Work>> &done, std::unique_lock<std::mutex> &lk)
{
    std::shared_ptr<Listener> l = mListener;
    if (done.empty() || !l)
        return;
    lk.unlock();
    l->onWorkDone_nb(shared_from_this(), std::move(done));
    lk.lock();
}

bool Component::process(std::unique_ptr<C2Work> &work, std::unique_lock<std::mutex> &lk)
{
    std::list<std::unique_ptr<C2Work>> done;
    const uint64_t index = work->input.ordinal.frameIndex.peeku();
    const bool eos = work->input.flags & C2FrameData::FLAG_END_OF_STREAM;
    const bool csd = work->input.flags & C2FrameData::FLAG_CODEC_CONFIG;
    const uint8_t *data = nullptr;
    size_t len = 0;
    std::unique_ptr<C2ReadView> view;
    if (!work->input.buffers.empty() && work->input.buffers[0]) {
        const auto &blocks = work->input.buffers[0]->data().linearBlocks();
        if (!blocks.empty()) {
            view = std::make_unique<C2ReadView>(blocks.front().map().get());
            if (view->error() != C2_OK) {
                fatal((c2_status_t)nv_c2_fatal_status_for_c2_error(view->error()), "cannot map input buffer");
                return true;
            }
            data = view->data();
            len = blocks.front().size();
        }
    }

    if (csd && !mDecoder) {
        mCsd.insert(mCsd.end(), data, data + len);
        work->result = C2_OK;
        work->workletsProcessed = 1u;
        work->worklets.front()->output.ordinal = work->input.ordinal;
        done.push_back(std::move(work));
    } else {
        if (!ensureDecoder())
            return true;
        if (!mOutputPool) {
            C2BlockPool::local_id_t poolId = C2BlockPool::BASIC_GRAPHIC;
            std::vector<std::unique_ptr<C2Param>> heap;
            if (mIntf->query_vb({}, {C2PortBlockPoolsTuning::output::PARAM_TYPE}, C2_DONT_BLOCK, &heap) == C2_OK &&
                heap.size() == 1 && heap[0]) {
                auto *p = C2PortBlockPoolsTuning::output::From(heap[0].get());
                if (p && p->flexCount() > 0)
                    poolId = p->m.values[0];
            }
            c2_status_t e = GetCodec2BlockPool(poolId, shared_from_this(), &mOutputPool);
            if (e != C2_OK) {
                char msg[96];
                snprintf(msg, sizeof(msg), "GetCodec2BlockPool(%llu) failed: %d", (unsigned long long)poolId, e);
                fatal((c2_status_t)nv_c2_fatal_status_for_c2_error(e), msg);
                return true;
            }
        }
        const NvC2PoolCallbacks cbs = poolCallbacks();
        const NvC2Output *outs = nullptr;
        size_t count = 0;
        mPending[index] = std::move(work);
        int st = nv_c2_decoder_queue(mDecoder, data, len, index, eos, csd, &cbs, &outs, &count);
        if (st == NVC2_STATUS_AGAIN) {
            work = std::move(mPending[index]);
            mPending.erase(index);
        }
        deliver(outs, count, &done);
        if (st == NVC2_STATUS_ERROR)
            fatal((c2_status_t)nv_c2_decoder_fatal_c2_status(mDecoder), nv_c2_decoder_last_error(mDecoder));
        if (st == NVC2_STATUS_AGAIN) {
            notify(done, lk);
            return false;
        }
    }
    notify(done, lk);
    return true;
}

void Component::loop()
{
    std::unique_lock<std::mutex> lk(mLock);
    while (!mQuit) {
        if (mError) {
            if (std::shared_ptr<Listener> l = mListener) {
                const c2_status_t st = mErrorStatus;
                lk.unlock();
                l->onError_nb(shared_from_this(), st);
                lk.lock();
            }
            mCv.wait(lk, [this] { return mQuit; });
            break;
        }
        if (mQueue.empty()) {
            if (mDecoder && mOutputPool) {
                const NvC2PoolCallbacks cbs = poolCallbacks();
                const NvC2Output *outs = nullptr;
                size_t count = 0;
                if (nv_c2_decoder_drain(mDecoder, &cbs, &outs, &count) == NVC2_STATUS_ERROR)
                    fatal((c2_status_t)nv_c2_decoder_fatal_c2_status(mDecoder), nv_c2_decoder_last_error(mDecoder));
                std::list<std::unique_ptr<C2Work>> done;
                deliver(outs, count, &done);
                notify(done, lk);
            }
            mCv.wait_for(lk, std::chrono::milliseconds(4), [this] { return mQuit || !mQueue.empty(); });
            continue;
        }
        std::unique_ptr<C2Work> work = std::move(mQueue.front());
        mQueue.pop_front();
        if (!process(work, lk)) {
            mQueue.push_front(std::move(work));
            mCv.wait_for(lk, std::chrono::milliseconds(4), [this] { return mQuit; });
        }
    }
}

/* ------------------------------------------------------------------ store */

std::shared_ptr<Store> Store::Open(std::string *error, NvC2StoreInfo *info)
{
    std::shared_ptr<Store> s(new Store());
    char err[512] = "";
    int rc = nv_c2_store_open(&s->mStore, info, err, sizeof(err));
    if (rc == NVC2_STORE_ERROR) {
        if (error)
            *error = err;
        return nullptr;
    }
    s->mReflector = std::make_shared<C2ReflectorHelper>();
    if (rc == NVC2_STORE_OK && info)
        ALOGI("NVDEC on %s (class 0x%x, %u engine(s)): %zu decoder(s)", info->name, info->nvdec_class,
              info->nvdec_engines, info->codec_count);
    return s;
}

Store::~Store() { nv_c2_store_close(mStore); }

int Store::verifyXml(const char *xml_path, std::string *message) const
{
    char buf[4096] = "";
    int rc = nv_c2_store_verify_xml_file(mStore, xml_path, buf, sizeof(buf));
    if (message)
        *message = buf;
    return rc;
}

bool decode_routed_here()
{
    char v[PROP_VALUE_MAX] = "";
    __system_property_get(kRouteProp, v);
    char log[256] = "";
    int level = NVC2_ROUTE_LOG_NONE;
    const bool routed = nv_c2_route_check(v, log, sizeof(log), &level);
    if (level == NVC2_ROUTE_LOG_INFO)
        ALOGI("%s", log);
    else if (level == NVC2_ROUTE_LOG_ERROR)
        ALOGE("%s", log);
    return routed;
}

bool Store::find(const C2String &name, NvC2CodecEntry *out) const
{
    return decode_routed_here() && nv_c2_store_find(mStore, name.c_str(), out);
}

c2_status_t Store::createComponent(C2String name, std::shared_ptr<C2Component> *const component)
{
    NvC2CodecEntry e{};
    if (!find(name, &e))
        return C2_NOT_FOUND;
    *component = std::make_shared<Component>(nv_c2_store_device(mStore), e, mNextId++, mReflector);
    return C2_OK;
}

c2_status_t Store::createInterface(C2String name, std::shared_ptr<C2ComponentInterface> *const interface)
{
    NvC2CodecEntry e{};
    if (!find(name, &e))
        return C2_NOT_FOUND;
    *interface = std::make_shared<Intf>(e.name, mNextId++, std::make_shared<IntfImpl>(mReflector, e));
    return C2_OK;
}

std::vector<std::shared_ptr<const C2Component::Traits>> Store::listComponents()
{
    std::vector<std::shared_ptr<const C2Component::Traits>> v;
    if (!decode_routed_here())
        return v;
    const size_t n = nv_c2_store_count(mStore);
    for (size_t i = 0; i < n; i++) {
        NvC2CodecEntry e{};
        if (!nv_c2_store_entry(mStore, i, &e))
            continue;
        auto t = std::make_shared<C2Component::Traits>();
        t->name = e.name;
        t->domain = C2Component::DOMAIN_VIDEO;
        t->kind = C2Component::KIND_DECODER;
        t->rank = NVC2_COMPONENT_RANK;
        t->mediaType = e.mime;
        t->owner = "default";
        v.push_back(t);
    }
    return v;
}

c2_status_t Store::query_sm(const std::vector<C2Param *> &stackParams, const std::vector<C2Param::Index> &heapParamIndices,
                            std::vector<std::unique_ptr<C2Param>> *const) const
{
    return stackParams.empty() && heapParamIndices.empty() ? C2_OK : C2_BAD_INDEX;
}

c2_status_t Store::config_sm(const std::vector<C2Param *> &params, std::vector<std::unique_ptr<C2SettingResult>> *const)
{
    return params.empty() ? C2_OK : C2_BAD_INDEX;
}

c2_status_t Store::querySupportedParams_nb(std::vector<std::shared_ptr<C2ParamDescriptor>> *const) const
{
    return C2_OK;
}

c2_status_t Store::querySupportedValues_sm(std::vector<C2FieldSupportedValuesQuery> &fields) const
{
    return fields.empty() ? C2_OK : C2_BAD_INDEX;
}

} // namespace nvc2
