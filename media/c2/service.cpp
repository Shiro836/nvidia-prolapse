/* SPDX-License-Identifier: Apache-2.0
 * android.hardware.media.c2@1.2-service-nvprolapse — vendor Codec2 HAL service.
 * Follows frameworks/av media/codec2/hidl/services/vendor.cpp (android-13);
 * all capability probing and media_codecs_c2.xml verification live in Rust (nv_c2_core.h).
 */
#define LOG_TAG "nvc2-service"
#include <C2Component.h>
#include <binder/ProcessState.h>
#include <codec2/hidl/1.2/ComponentStore.h>
#include <hidl/HidlTransportSupport.h>
#include <hwminijail/HardwareMinijail.h>
#include <log/log.h>

#include <csignal>
#include <string>

#include "NvC2Component.h"

namespace {
constexpr char kSeccompPolicy[] = "/odm/etc/seccomp_policy/android.hardware.media.c2@1.2-nvprolapse.policy";
constexpr char kCodecsXml[] = "/odm/etc/media_codecs_c2.xml";
} // namespace

int main()
{
    using namespace ::android;
    signal(SIGPIPE, SIG_IGN);
    hardware::SetupMinijail(kSeccompPolicy);

    std::string err;
    NvC2StoreInfo info{};
    std::shared_ptr<nvc2::Store> impl = nvc2::Store::Open(&err, &info);
    if (!impl) {
        ALOGE("no NVDEC store: %s", err.c_str());
        return 1;
    }
    std::string msg;
    const int startup = impl->verifyXml(kCodecsXml, &msg);
    if (startup == NVC2_STARTUP_EXIT_NO_NVDEC) {
        ALOGI("%s", msg.c_str());
        return 0;
    }
    if (startup != NVC2_STARTUP_START) {
        ALOGE("%s", msg.c_str());
        return 1;
    }

    ProcessState::initWithDriver("/dev/vndbinder");
    ProcessState::self()->startThreadPool();
    hardware::configureRpcThreadpool(8, true /* callerWillJoin */);

    using namespace ::android::hardware::media::c2::V1_2;
    sp<IComponentStore> store = new utils::ComponentStore(impl);
    if (store->registerAsService("default") != OK) {
        ALOGE("cannot register IComponentStore/default (VINTF manifest fragment missing?)");
        return 1;
    }
    ALOGI("IComponentStore/default registered, %zu decoder(s)", impl->codecCount());
    hardware::joinRpcThreadpool();
    return 0;
}
