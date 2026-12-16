/*
 * Copyright 2023 LibreMobileOS
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.libremobileos.yifan.face;

import android.util.Log;

import org.tensorflow.lite.Delegate;

/** XNNPACK for TFLite: the system's own TFLite is built without it and ignores setUseXNNPACK. */
/* package-private */ final class XnnpackDelegate implements Delegate {
    private static final boolean LOADED = load();

    private long handle;

    private XnnpackDelegate(long handle) {
        this.handle = handle;
    }

    /** Returns null where the library is missing; TFLite then does the work itself, slower. */
    /* package-private */ static XnnpackDelegate createOrNull(int numThreads) {
        final long handle = LOADED ? create(numThreads) : 0;
        return handle != 0 ? new XnnpackDelegate(handle) : null;
    }

    @Override
    public long getNativeHandle() {
        return handle;
    }

    @Override
    public void close() {
        if (handle != 0) delete(handle);
        handle = 0;
    }

    private static boolean load() {
        try {
            System.loadLibrary("yifan_xnnpack");
            return true;
        } catch (UnsatisfiedLinkError e) {
            Log.w("FaceModel", "No XNNPACK, recognition will be slower", e);
            return false;
        }
    }

    private static native long create(int threads);

    private static native void delete(long handle);
}
