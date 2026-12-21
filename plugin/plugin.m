// SPDX-License-Identifier: GPL-2.0-or-later
//
// An OBS video filter that trails whatever is nearer than a cutoff distance with three delayed copies of itself:
// red, then blue, then green, each later than the one before, between the foreground and the background. Standing
// still, the copies sit hidden behind the foreground; moving, they follow it. The distance comes from Depth Pro 2,
// run with Core ML on a background queue: the picture keeps the source's size and frame rate, and the mask follows
// it at the model's. Asked to, it gives the layers to people only: Apple's Vision says where they are, beside the model.

#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
#include <obs-module.h>
#include <util/platform.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>

OBS_DECLARE_MODULE()

MODULE_EXPORT const char *obs_module_description(void)
{
	return "Trails the foreground of a source with three delayed copies or their outlines, in colors, with Depth Pro 2";
}

// Depth in meters is focal length / (width * inverse depth), and an OBS source carries no focal length.
// ponytail: one assumed lens, about 71 degrees across, so the cutoff is in approximate meters and the slider
// absorbs the error. Add a field-of-view setting if true meters ever matter.
static const float focalOverWidth = 0.7f;

// Past frames kept for the trails, at the model's input size: 1.6 s of video at 60 frames per second.
// ponytail: a fixed count, about 90 MB of video memory at 640x360 and four times that at 1280x720. The longest
// trail, three layers 500 ms apart, needs 1.5 s; size the ring from the delay if a larger model makes it too heavy.
enum { RING = 96 };

// Moments whose outlines can be flying off at one time, each in the three colors.
enum { FLIGHTS = 3 };

// The looks: named sets of the settings that make one. Choosing one writes its values into those settings, which
// can then be changed further.
static const struct {
	const char *name, *label;
	double outline, width, glow, zoom;
} looks[] = {
	{"filled", "Filled trails", 0.0, 1.5, 0.4, 0.0},
	{"outlines", "Neon outlines", 1.0, 1.5, 0.4, 0.0},
	{"thin", "Thin neon outlines", 1.0, 0.45, 0.15, 0.0},
	{"wide", "Wide neon outlines", 1.0, 3.0, 0.4, 0.0},
	{"both", "Filled trails and outlines", 0.5, 1.5, 0.4, 0.0},
	{"fly", "Thin outlines that fly off", 1.0, 0.45, 0.15, 0.6},
};

static void apply_look(obs_data_t *settings)
{
	const char *name = obs_data_get_string(settings, "look");
	for (size_t i = 0; i < sizeof(looks) / sizeof(*looks); i++)
		if (strcmp(name, looks[i].name) == 0) {
			obs_data_set_double(settings, "outline", looks[i].outline);
			obs_data_set_double(settings, "width", looks[i].width);
			obs_data_set_double(settings, "glow", looks[i].glow);
			obs_data_set_double(settings, "zoom", looks[i].zoom);
		}
}

/// Leaves of `m`, which is `w` x `h` and says how sure a person is at each point, only its largest patch, as 255: a
/// patch is the points that are at least half sure and touch. In a dark room a laptop's lid can pass for a person,
/// and it is a patch of its own.
/// ponytail: a hand that rests on such a thing joins the two into one patch; and with nobody in the picture the
/// largest patch is that thing. Choose the patch behind the part that is kept as it is, if either shows.
static int largest_patch(uint8_t *m, int w, int h, int32_t *label, int32_t *todo)
{
	int n = w * h, best = 0, most = 0, patches = 0;
	memset(label, 0, (size_t)n * sizeof(*label));
	for (int i = 0; i < n; i++) {
		if (m[i] < 128 || label[i])
			continue;
		int size = 0, top = 0;
		label[i] = ++patches;
		todo[top++] = i;
		while (top) {
			int at = todo[--top], x = at % w;
			int next[4] = {x > 0 ? at - 1 : -1, x < w - 1 ? at + 1 : -1, at - w, at + w < n ? at + w : -1};
			size++;
			for (int k = 0; k < 4; k++)
				if (next[k] >= 0 && m[next[k]] >= 128 && !label[next[k]]) {
					label[next[k]] = patches;
					todo[top++] = next[k];
				}
		}
		if (size > most) {
			most = size;
			best = patches;
		}
	}
	for (int i = 0; i < n; i++)
		m[i] = best && label[i] == best ? 255 : 0;
	return most;
}

@interface TrailsFilter : NSObject {
@public
	obs_source_t *source;
	dispatch_queue_t queue; // loads and runs the model, one block at a time
	dispatch_queue_t eyes;  // looks for people, one frame at a time, beside the model
	_Atomic(float) people;  // 0: all that is nearer than the cutoff gets the layers; 1: only the people among it
	_Atomic(float) motion;  // how much movement of the foreground raises the layers by itself (0: not at all)
	_Atomic(float) moving;  // how much of the foreground changed between the model's last two answers
	atomic_bool looking;    // a frame is with `eyes`
	_Atomic(float) cutoff, delay, opacity, blur, outline, rim, glow, still, zoom, life, every;
	_Atomic(float) area[4], keep[4]; // left, top, right, bottom: of the layers, and of the part that is kept as it is
	_Atomic(uint32_t) tints[3]; // the colors of the layers, as OBS keeps a color: 0xAABBGGRR
	_Atomic(int) pulse;         // a program changes it to send an outline off
	char look[16];              // the look last applied; the thread that updates only
	atomic_bool busy; // a frame is with the queue

	// Graphics thread only.
	gs_effect_t *effect;
	gs_texrender_t *picture;    // the filter's input, at its own size
	gs_texrender_t *ring[RING]; // past frames at the model's size: the picture, with the foreground as alpha
	double times[RING];         // when each was stored, on `clock`
	int head, count;            // the newest frame of the ring, and how many it holds
	double clock;               // seconds of video so far
	float shown;                // the opacity drawn, on its way to the one set
	float stir;                 // `moving`, up at once and down in about a second
	float eased[3];             // outline, width and glow as drawn, on their way to the ones set
	long stores;                // frames stored so far
	struct {
		int frame;   // the place in the ring of the frame whose outline flies
		long stored; // `stores` when it left: after RING more, that place holds another frame
		double born; // on `clock`
		float zoom, width; // as set when it left: a look that comes later does not change one in the air
	} flights[FLIGHTS];
	int nextFlight, pulseSeen;
	double lastFlight; // when the last one left
	BOOL owed;         // one is to leave as soon as there is a place
	BOOL fresh;                 // OBS has moved to a new frame since the last one was stored
	gs_stagesurf_t *stage;
	gs_texture_t *maskTexture;
	gs_texture_t *peopleTexture;

	pthread_mutex_t lock; // guards the nine below
	int width, height;    // the model's input size, 0 until a model is loaded
	uint8_t *input;       // RGBA, the frame the model runs on next
	_Float16 *mask;       // inverse depth of the last frame it ran on
	uint8_t *was;         // where the foreground was in the answer before, for `moving`
	BOOL maskDirty;
	uint8_t *person;      // where the people are in the last frame looked at, 255 on them
	int personWidth, personHeight;
	BOOL personDirty;

	// `eyes` only.
	VNGeneratePersonSegmentationRequest *finder;
	CVPixelBufferRef seen; // the frame it looks at, BGRA
	uint8_t *sight;        // its answer, while the largest patch is found in it
	int32_t *label, *todo; // and what that needs
	int sightSize;         // points in each of the three
	int looks;             // frames looked at
	uint64_t looked;       // nanoseconds in those after the first ten
	BOOL blind;            // Vision gave no answer: it is not asked again

	// Queue only.
	MLModel *model;
	MLState *state; // the earlier frames of a model with a temporal window, nil for a single-frame model
	MLMultiArray *frame;
	id<MLFeatureProvider> features;
	NSString *outputName;
	NSString *loaded; // the model and size last asked for
	NSURL *compiled;  // the temporary compiled copy of an .mlpackage
	int timed;        // predictions since the model was loaded
	uint64_t spent;   // nanoseconds in those after the first ten, which include the warm-up
}
@end

@implementation TrailsFilter

- (instancetype)init
{
	if ((self = [super init])) {
		queue = dispatch_queue_create("depth-rgb-trails", DISPATCH_QUEUE_SERIAL);
		eyes = dispatch_queue_create("depth-rgb-trails-people", DISPATCH_QUEUE_SERIAL);
		for (int i = 0; i < FLIGHTS; i++)
			flights[i].born = -1e9;
		lastFlight = -1e9;
		pthread_mutex_init(&lock, NULL);
	}
	return self;
}

- (void)dealloc
{
	pthread_mutex_destroy(&lock);
	free(input);
	free(mask);
	free(was);
	free(person);
	free(sight);
	free(label);
	free(todo);
	CVPixelBufferRelease(seen);
}

- (void)unload
{
	model = nil;
	state = nil;
	if (compiled)
		[NSFileManager.defaultManager removeItemAtURL:compiled error:nil];
	compiled = nil;
	pthread_mutex_lock(&lock);
	width = height = 0;
	pthread_mutex_unlock(&lock);
}

/// On the queue. `function` names one input size of a package with several, `res_<W>x<H>`; empty is its default.
- (void)load:(NSString *)path function:(NSString *)function
{
	NSString *wanted = [NSString stringWithFormat:@"%@ %@", path, function];
	if ([wanted isEqualToString:loaded])
		return;
	loaded = wanted;
	[self unload];
	// A file inside the package stands for the package, for a file dialog that opens it as a folder.
	for (NSString *p = path; p.length > 1; p = p.stringByDeletingLastPathComponent)
		if ([p.pathExtension isEqualToString:@"mlpackage"])
			path = p;
	if (!path.length)
		return;

	NSError *error;
	NSURL *url = [NSURL fileURLWithPath:path];
	if (![path.pathExtension isEqualToString:@"mlmodelc"]) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations" // the synchronous form: this queue is the place to wait
		url = compiled = [MLModel compileModelAtURL:url error:&error];
#pragma clang diagnostic pop
	}
	MLModelConfiguration *config = [MLModelConfiguration new];
	config.computeUnits = MLComputeUnitsCPUAndGPU; // the packages are exported for the GPU
	config.functionName = function.length ? function : nil;
	MLModel *candidate = url ? [MLModel modelWithContentsOfURL:url configuration:config error:&error] : nil;
	if (url && !candidate && function.length) { // a package exported at one size has no such function
		blog(LOG_WARNING, "[depth-rgb-trails] %s has no size %s; using its default", path.lastPathComponent.UTF8String,
		     function.UTF8String);
		config.functionName = nil;
		candidate = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
	}
	MLFeatureDescription *in = candidate.modelDescription.inputDescriptionsByName.allValues.firstObject;
	NSArray<NSNumber *> *shape = in.multiArrayConstraint.shape; // 1, 3, H, W
	if (shape.count != 4) {
		blog(LOG_ERROR, "[depth-rgb-trails] cannot load %s %s: %s", path.UTF8String, function.UTF8String,
		     error ? error.localizedDescription.UTF8String : "its input is not one RGB frame");
		[self unload];
		return;
	}
	int h = shape[2].intValue, w = shape[3].intValue;
	frame = [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeFloat16 error:&error];
	features = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{in.name: frame} error:&error];
	outputName = candidate.modelDescription.outputDescriptionsByName.allKeys.firstObject;
	state = candidate.modelDescription.stateDescriptionsByName.count ? [candidate newState] : nil;
	model = candidate;
	timed = 0;
	spent = 0;

	pthread_mutex_lock(&lock);
	free(input);
	free(mask);
	free(was);
	input = calloc((size_t)w * h, 4);
	mask = calloc((size_t)w * h, sizeof(_Float16));
	was = calloc((size_t)w * h, 1);
	width = w;
	height = h;
	maskDirty = YES; // all zero, which is infinitely far: no foreground until the model's first answer
	pthread_mutex_unlock(&lock);
	blog(LOG_INFO, "[depth-rgb-trails] loaded %s at %dx%d, %s", path.lastPathComponent.UTF8String, w, h,
	     state ? "with a temporal window" : "single frame");
}

/// On the queue: runs the model on `input` and leaves its inverse depth in `mask`.
- (void)infer
{
	if (!model)
		return;
	int w = width, h = height, n = w * h; // only this queue changes them
	[frame getMutableBytesWithHandler:^(void *bytes, NSInteger size, NSArray<NSNumber *> *strides) {
		_Float16 *rgb = bytes; // planar, in [0, 1]
		pthread_mutex_lock(&self->lock);
		for (int i = 0; i < n; i++) {
			const uint8_t *rgba = self->input + 4 * i;
			rgb[i] = rgba[0] / 255.0f;
			rgb[n + i] = rgba[1] / 255.0f;
			rgb[2 * n + i] = rgba[2] / 255.0f;
		}
		pthread_mutex_unlock(&self->lock);
	}];

	NSError *error;
	uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
	id<MLFeatureProvider> result = state ? [model predictionFromFeatures:features usingState:state error:&error]
					     : [model predictionFromFeatures:features error:&error];
	MLMultiArray *depth = [result featureValueForName:outputName].multiArrayValue; // 1, H, W
	if (++timed > 10)
		spent += clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start;
	if (timed == 110) // once per model: whether this Mac keeps up is the first thing to know
		blog(LOG_INFO, "[depth-rgb-trails] the model takes %.1f ms a frame here: the mask follows at up to %.0f frames a second",
		     spent / 1e8, 1e11 / spent);
	NSUInteger rank = depth.shape.count;
	if (rank < 2 || depth.dataType != MLMultiArrayDataTypeFloat16 || depth.shape[rank - 2].intValue != h ||
	    depth.shape[rank - 1].intValue != w) {
		blog(LOG_ERROR, "[depth-rgb-trails] no depth from the model: %s",
		     error ? error.localizedDescription.UTF8String : "its output is not float16 of the input's size");
		[self unload];
		return;
	}
	NSInteger rowStride = depth.strides[rank - 2].integerValue;
	[depth getBytesWithHandler:^(const void *bytes, NSInteger size) {
		pthread_mutex_lock(&self->lock);
		for (int y = 0; y < h; y++)
			memcpy(self->mask + y * w, (const _Float16 *)bytes + y * rowStride, w * sizeof(_Float16));
		self->maskDirty = YES;
		// How much moves: of the upper three quarters (the desk and the instrument are below), the points that came into
		// the foreground or left it, as a part of the foreground. Arms that are raised or waved change many of them.
		// ponytail: every second point each way; the people mask is not used, so a chair that is moved counts too.
		const float near = focalOverWidth / fmaxf(atomic_load(&self->cutoff), 0.01f);
		int changed = 0, fore = 0, seen = 0;
		for (int y = 0; y < h * 3 / 4; y += 2)
			for (int x = 0; x < w; x += 2) {
				const int i = y * w + x;
				const uint8_t f = (float)self->mask[i] > near;
				changed += f != self->was[i];
				fore += f;
				seen++;
				self->was[i] = f;
			}
		atomic_store(&self->moving, (float)changed / fmaxf(fore, 0.03f * seen));
		pthread_mutex_unlock(&self->lock);
	}];
}

/// On `eyes`: finds the people in `input`, and leaves where they are in `person`.
- (void)findPeople
{
	if (blind)
		return;
	pthread_mutex_lock(&lock);
	int w = width, h = height;
	if (w && (!seen || CVPixelBufferGetWidth(seen) != (size_t)w || CVPixelBufferGetHeight(seen) != (size_t)h)) {
		CVPixelBufferRelease(seen);
		seen = NULL;
		CVPixelBufferCreate(NULL, w, h, kCVPixelFormatType_32BGRA, NULL, &seen);
	}
	if (w && seen) {
		CVPixelBufferLockBaseAddress(seen, 0);
		uint8_t *rows = CVPixelBufferGetBaseAddress(seen);
		size_t stride = CVPixelBufferGetBytesPerRow(seen);
		for (int y = 0; y < h; y++) {
			const uint8_t *rgba = input + (size_t)4 * w * y;
			uint8_t *bgra = rows + stride * y;
			for (int x = 0; x < w; x++, rgba += 4, bgra += 4) {
				bgra[0] = rgba[2];
				bgra[1] = rgba[1];
				bgra[2] = rgba[0];
				bgra[3] = 255;
			}
		}
		CVPixelBufferUnlockBaseAddress(seen, 0);
	}
	pthread_mutex_unlock(&lock);
	if (!w || !seen)
		return;

	if (!finder) {
		finder = [VNGeneratePersonSegmentationRequest new];
		// Of its three: the fast one finds nobody in a dark room, and the accurate one takes 70 ms a frame and more.
		finder.qualityLevel = VNGeneratePersonSegmentationRequestQualityLevelBalanced;
		finder.outputPixelFormat = kCVPixelFormatType_OneComponent8;
	}
	NSError *error;
	uint64_t start = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
	BOOL asked = [[[VNImageRequestHandler alloc] initWithCVPixelBuffer:seen options:@{}] performRequests:@[finder] error:&error];
	CVPixelBufferRef found = asked ? finder.results.firstObject.pixelBuffer : NULL;
	int fw = found ? (int)CVPixelBufferGetWidth(found) : 0, fh = found ? (int)CVPixelBufferGetHeight(found) : 0;
	if (!fw || !fh) {
		blog(LOG_ERROR, "[depth-rgb-trails] Vision does not say where people are (%s): all of the foreground gets the layers",
		     error ? error.localizedDescription.UTF8String : "no answer");
		blind = YES;
		pthread_mutex_lock(&lock);
		if (person)
			memset(person, 255, (size_t)personWidth * personHeight);
		personDirty = person != NULL;
		pthread_mutex_unlock(&lock);
		return;
	}
	if (sightSize != fw * fh) {
		sightSize = fw * fh;
		sight = realloc(sight, (size_t)sightSize);
		label = realloc(label, (size_t)sightSize * sizeof(*label));
		todo = realloc(todo, (size_t)sightSize * sizeof(*todo));
	}
	CVPixelBufferLockBaseAddress(found, kCVPixelBufferLock_ReadOnly);
	const uint8_t *answer = CVPixelBufferGetBaseAddress(found);
	size_t stride = CVPixelBufferGetBytesPerRow(found);
	for (int y = 0; y < fh; y++)
		memcpy(sight + (size_t)fw * y, answer + stride * y, (size_t)fw);
	CVPixelBufferUnlockBaseAddress(found, kCVPixelBufferLock_ReadOnly);
	int size = largest_patch(sight, fw, fh, label, todo);
	if (++looks > 10)
		looked += clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - start;
	if (looks == 110) // once: whether this Mac keeps up, and whether there is somebody
		blog(LOG_INFO, "[depth-rgb-trails] looking for people takes %.1f ms a frame here; they fill %.0f%% of the picture now",
		     looked / 1e8, 100.0 * size / sightSize);

	pthread_mutex_lock(&lock);
	if (personWidth != fw || personHeight != fh) {
		free(person);
		person = malloc((size_t)sightSize);
		personWidth = fw;
		personHeight = fh;
	}
	memcpy(person, sight, (size_t)sightSize);
	personDirty = YES;
	pthread_mutex_unlock(&lock);
}

/// Draws the filter's input into `picture`, at its own size.
- (BOOL)capture:(obs_source_t *)target parent:(obs_source_t *)parent width:(uint32_t)sw height:(uint32_t)sh
{
	if (!picture)
		picture = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
	gs_texrender_reset(picture);
	gs_blend_state_push();
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
	BOOL drawn = gs_texrender_begin(picture, sw, sh);
	if (drawn) {
		uint32_t flags = obs_source_get_output_flags(target);
		struct vec4 clear;
		vec4_zero(&clear);
		gs_clear(GS_CLEAR_COLOR, &clear, 0.0f, 0);
		gs_ortho(0.0f, (float)sw, 0.0f, (float)sh, -100.0f, 100.0f);
		if (target == parent && !(flags & (OBS_SOURCE_CUSTOM_DRAW | OBS_SOURCE_ASYNC)))
			obs_source_default_render(target);
		else
			obs_source_video_render(target);
		gs_texrender_end(picture);
	}
	gs_blend_state_pop();
	return drawn;
}

/// The uniforms both techniques read.
- (void)bind:(gs_texture_t *)image
{
	gs_effect_set_texture(gs_effect_get_param_by_name(effect, "image"), image);
	gs_effect_set_texture(gs_effect_get_param_by_name(effect, "depth"), maskTexture);
	gs_effect_set_float(gs_effect_get_param_by_name(effect, "scale"), focalOverWidth);
	gs_effect_set_float(gs_effect_get_param_by_name(effect, "cutoff"), atomic_load(&cutoff));
	// Until Vision's first answer, all of the foreground gets the layers.
	gs_effect_set_texture(gs_effect_get_param_by_name(effect, "people"), peopleTexture);
	gs_effect_set_float(gs_effect_get_param_by_name(effect, "only"), peopleTexture ? atomic_load(&people) : 0.0f);
}

/// The uniforms that Draw and Fly both read. An effect forgets every value when a technique ends, so they are set
/// before each.
- (void)bindLayers:(gs_texture_t *)recent
{
	static const char *const tintNames[] = {"tint1", "tint2", "tint3"};
	for (int i = 0; i < 3; i++) {
		struct vec4 tint;
		vec4_from_rgba(&tint, atomic_load(&tints[i]));
		gs_effect_set_vec4(gs_effect_get_param_by_name(effect, tintNames[i]), &tint);
	}
	struct vec2 grain; // one pixel of a stored frame
	vec2_set(&grain, 1.0f / gs_texture_get_width(recent), 1.0f / gs_texture_get_height(recent));
	gs_effect_set_vec2(gs_effect_get_param_by_name(effect, "grain"), &grain);
	gs_effect_set_float(gs_effect_get_param_by_name(effect, "width"), eased[1]);
	struct vec4 box;
	vec4_set(&box, atomic_load(&area[0]), atomic_load(&area[1]), atomic_load(&area[2]), atomic_load(&area[3]));
	gs_effect_set_vec4(gs_effect_get_param_by_name(effect, "area"), &box);
	struct vec2 center; // of the area: the flying outlines grow away from it
	vec2_set(&center, (box.x + box.z) / 2.0f, (box.y + box.w) / 2.0f);
	gs_effect_set_vec2(gs_effect_get_param_by_name(effect, "center"), &center);
	vec4_set(&box, atomic_load(&keep[0]), atomic_load(&keep[1]), atomic_load(&keep[2]), atomic_load(&keep[3]));
	gs_effect_set_vec4(gs_effect_get_param_by_name(effect, "keep"), &box);
}

/// Adds `picture` to the ring, scaled to the model's `w` x `h`, with what gets the layers now as its alpha: the
/// foreground, or the people in it.
- (void)storeWidth:(int)w height:(int)h
{
	if (count && clock - times[head] > 1.0) // the source was out of sight: its old frames are not a trail
		count = 0;
	int next = (head + 1) % RING;
	if (!ring[next])
		ring[next] = gs_texrender_create(GS_RGBA, GS_ZS_NONE);
	gs_texrender_reset(ring[next]);
	gs_blend_state_push();
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_ZERO);
	if (gs_texrender_begin(ring[next], w, h)) {
		gs_texture_t *image = gs_texrender_get_texture(picture);
		// ponytail: the whole source stretched to the model's shape, which is 16:9 in the released packages.
		// A source of another shape gets a distorted frame; export a model of its shape if the depth suffers.
		gs_ortho(0.0f, (float)w, 0.0f, (float)h, -100.0f, 100.0f);
		[self bind:image];
		while (gs_effect_loop(effect, "Store"))
			gs_draw_sprite(image, 0, w, h);
		gs_texrender_end(ring[next]);
		head = next;
		times[head] = clock;
		stores++;
		if (count < RING)
			count++;
	}
	gs_blend_state_pop();
}

/// Once per stored frame: sends the outline of the newest frame off, if one is due. One is due when a program
/// changed `pulse`, and every `every` seconds while the layers show. They leave a third of their life apart at
/// the least, so that there is always a place: a press that comes sooner waits that long.
- (void)launch
{
	int told = atomic_load(&pulse);
	double gap = atomic_load(&every), span = atomic_load(&life);
	if (told != pulseSeen)
		owed = YES;
	pulseSeen = told;
	if (gap > 0.0 && shown > 0.02f && clock - lastFlight >= gap)
		owed = YES;
	if (atomic_load(&zoom) == 0.0f)
		owed = NO;
	if (!owed || clock - lastFlight < span / FLIGHTS)
		return;
	owed = NO;
	flights[nextFlight].frame = head;
	flights[nextFlight].stored = stores;
	flights[nextFlight].born = lastFlight = clock;
	flights[nextFlight].zoom = atomic_load(&zoom);
	flights[nextFlight].width = atomic_load(&rim);
	nextFlight = (nextFlight + 1) % FLIGHTS;
}

/// Copies the newest frame of the ring into `input`, for the model.
- (BOOL)handOverWidth:(int)w height:(int)h
{
	if (!stage || gs_stagesurface_get_width(stage) != (uint32_t)w || gs_stagesurface_get_height(stage) != (uint32_t)h) {
		gs_stagesurface_destroy(stage);
		stage = gs_stagesurface_create(w, h, GS_RGBA);
	}
	gs_stage_texture(stage, gs_texrender_get_texture(ring[head]));
	uint8_t *data;
	uint32_t linesize;
	if (!gs_stagesurface_map(stage, &data, &linesize))
		return NO;
	pthread_mutex_lock(&lock);
	BOOL fits = width == w && height == h; // not if the model was replaced meanwhile
	for (int y = 0; fits && y < h; y++)
		memcpy(input + (size_t)4 * w * y, data + (size_t)linesize * y, (size_t)4 * w);
	pthread_mutex_unlock(&lock);
	gs_stagesurface_unmap(stage);
	return fits;
}

/// The newest frame of the ring that is at least `age` seconds old, or the oldest it holds.
- (gs_texture_t *)frameAged:(double)age
{
	int index = head;
	for (int back = 0; back < count; back++) {
		index = (head - back + RING) % RING;
		if (clock - times[index] >= age)
			break;
	}
	return gs_texrender_get_texture(ring[index]);
}

- (void)render
{
	obs_source_t *target = obs_filter_get_target(source), *parent = obs_filter_get_parent(source);
	uint32_t sw = target ? obs_source_get_base_width(target) : 0, sh = target ? obs_source_get_base_height(target) : 0;
	pthread_mutex_lock(&lock);
	int w = width, h = height;
	pthread_mutex_unlock(&lock);
	if (!effect || !parent || !sw || !sh || !w) {
		obs_source_skip_video_filter(source);
		return;
	}
	const bool srgb = gs_framebuffer_srgb_enabled();
	gs_enable_framebuffer_srgb(false); // every pass here copies the picture's values as they are

	// Once per OBS frame, however often it is drawn: the picture, then the ring, then the model if it is free.
	// ponytail: the mask is one or two frames behind the picture; delay the picture to match if fast motion shows it.
	if (fresh && [self capture:target parent:parent width:sw height:sh]) {
		fresh = NO;
		pthread_mutex_lock(&lock);
		if (maskDirty && width == w && height == h) {
			if (maskTexture && (gs_texture_get_width(maskTexture) != (uint32_t)w || gs_texture_get_height(maskTexture) != (uint32_t)h)) {
				gs_texture_destroy(maskTexture);
				maskTexture = NULL;
			}
			if (!maskTexture)
				maskTexture = gs_texture_create(w, h, GS_R16F, 1, NULL, GS_DYNAMIC);
			gs_texture_set_image(maskTexture, (const uint8_t *)mask, w * sizeof(_Float16), false);
			maskDirty = NO;
		}
		if (personDirty) {
			if (peopleTexture && (gs_texture_get_width(peopleTexture) != (uint32_t)personWidth ||
					      gs_texture_get_height(peopleTexture) != (uint32_t)personHeight)) {
				gs_texture_destroy(peopleTexture);
				peopleTexture = NULL;
			}
			if (!peopleTexture)
				peopleTexture = gs_texture_create(personWidth, personHeight, GS_R8, 1, NULL, GS_DYNAMIC);
			gs_texture_set_image(peopleTexture, person, personWidth, false);
			personDirty = NO;
		}
		pthread_mutex_unlock(&lock);
		if (maskTexture) {
			[self storeWidth:w height:h];
			if (count)
				[self launch];
			if (count && !atomic_exchange(&busy, true)) {
				if ([self handOverWidth:w height:h]) {
					dispatch_async(queue, ^{
						[self infer];
						atomic_store(&self->busy, false);
					});
					// The same frame, if the people are wanted and the last look is over.
					if (atomic_load(&people) > 0.0f && !atomic_exchange(&looking, true))
						dispatch_async(eyes, ^{
							[self findPeople];
							atomic_store(&self->looking, false);
						});
				} else
					atomic_store(&busy, false);
			}
		}
	}

	gs_texture_t *image = picture ? gs_texrender_get_texture(picture) : NULL;
	if (!image || !maskTexture || !count) {
		gs_enable_framebuffer_srgb(srgb);
		obs_source_skip_video_filter(source);
		return;
	}
	// From the top: the foreground, its copy one delay ago in red, two in blue, three in green, the background.
	double step = atomic_load(&delay);
	float spread = atomic_load(&blur);
	gs_texture_t *recent = gs_texrender_get_texture(ring[head]);
	struct vec2 texel;
	vec2_set(&texel, spread / gs_texture_get_width(recent), spread / gs_texture_get_height(recent));
	[self bind:image];
	gs_effect_set_texture(gs_effect_get_param_by_name(effect, "recent"), recent);
	gs_effect_set_texture(gs_effect_get_param_by_name(effect, "ghost1"), [self frameAged:step]);
	gs_effect_set_texture(gs_effect_get_param_by_name(effect, "ghost2"), [self frameAged:2 * step]);
	gs_effect_set_texture(gs_effect_get_param_by_name(effect, "ghost3"), [self frameAged:3 * step]);
	gs_effect_set_float(gs_effect_get_param_by_name(effect, "opacity"), shown);
	gs_effect_set_vec2(gs_effect_get_param_by_name(effect, "texel"), &texel);
	gs_effect_set_texture(gs_effect_get_param_by_name(effect, "held"), [self frameAged:0.1]);
	gs_effect_set_float(gs_effect_get_param_by_name(effect, "outline"), eased[0]);
	gs_effect_set_float(gs_effect_get_param_by_name(effect, "glow"), eased[2]);
	gs_effect_set_float(gs_effect_get_param_by_name(effect, "still"), atomic_load(&still));
	[self bindLayers:recent];
	gs_blend_state_push();
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_INVSRCALPHA);
	while (gs_effect_loop(effect, "Draw"))
		gs_draw_sprite(image, 0, sw, sh);
	// The outlines that are flying off, each a pass of light added to the picture: OBS binds eight textures to
	// a pass, and the pass above has seven. One is quick at first and slows, and fades as it goes. Its three
	// colors go at three paces, so they leave as one line and come apart.
	// ponytail: at 60 frames a second the ring holds 1.6 s, and a flight that lasts longer ends there.
	double span = atomic_load(&life);
	gs_blend_function(GS_BLEND_ONE, GS_BLEND_ONE);
	for (int i = 0; i < FLIGHTS && span > 0.0; i++) {
		float grow = flights[i].zoom;
		double age = (clock - flights[i].born) / span;
		if (grow == 0.0f || age >= 1.0 || stores - flights[i].stored >= RING - 1)
			continue;
		float gone = (float)(1.0 - (1.0 - age) * (1.0 - age)); // how far it has come, 0 to 1
		struct vec4 at;
		vec4_set(&at, fmaxf(0.05f, 1.0f + grow * gone * 0.55f), fmaxf(0.05f, 1.0f + grow * gone * 0.8f),
			 fmaxf(0.05f, 1.0f + grow * gone * 1.05f), shown * (float)((1.0 - age) * (1.0 - age)));
		[self bind:image];
		[self bindLayers:recent];
		gs_effect_set_float(gs_effect_get_param_by_name(effect, "width"), flights[i].width);
		gs_effect_set_texture(gs_effect_get_param_by_name(effect, "fly"), gs_texrender_get_texture(ring[flights[i].frame]));
		gs_effect_set_vec4(gs_effect_get_param_by_name(effect, "flyAt"), &at);
		while (gs_effect_loop(effect, "Fly"))
			gs_draw_sprite(image, 0, sw, sh);
	}
	gs_blend_state_pop();
	gs_enable_framebuffer_srgb(srgb);
}

@end

static const char *filter_name(void *unused)
{
	return "Depth RGB Trails";
}

static void filter_update(void *data, obs_data_t *settings)
{
	TrailsFilter *filter = (__bridge TrailsFilter *)data;
	// A look that a program has just set, over obs-websocket, is applied here: the dialog applies its own.
	const char *look = obs_data_get_string(settings, "look");
	if (strcmp(look, filter->look) != 0) {
		snprintf(filter->look, sizeof(filter->look), "%s", look);
		apply_look(settings);
	}
	atomic_store(&filter->cutoff, (float)obs_data_get_double(settings, "cutoff"));
	atomic_store(&filter->delay, (float)obs_data_get_int(settings, "delay") / 1000.0f);
	atomic_store(&filter->opacity, (float)obs_data_get_double(settings, "opacity"));
	atomic_store(&filter->blur, (float)obs_data_get_double(settings, "blur"));
	atomic_store(&filter->outline, (float)obs_data_get_double(settings, "outline"));
	atomic_store(&filter->rim, (float)obs_data_get_double(settings, "width"));
	atomic_store(&filter->glow, (float)obs_data_get_double(settings, "glow"));
	atomic_store(&filter->still, (float)obs_data_get_double(settings, "still"));
	atomic_store(&filter->people, obs_data_get_bool(settings, "people") ? 1.0f : 0.0f);
	atomic_store(&filter->motion, (float)obs_data_get_double(settings, "motion"));
	atomic_store(&filter->zoom, (float)obs_data_get_double(settings, "zoom"));
	atomic_store(&filter->life, (float)obs_data_get_double(settings, "life"));
	atomic_store(&filter->every, (float)obs_data_get_double(settings, "every"));
	atomic_store(&filter->pulse, (int)obs_data_get_int(settings, "pulse"));
	static const char *const sides[] = {"left", "top", "right", "bottom"};
	static const char *const kept[] = {"keep_left", "keep_top", "keep_right", "keep_bottom"};
	for (int i = 0; i < 4; i++) {
		atomic_store(&filter->area[i], (float)obs_data_get_double(settings, sides[i]));
		atomic_store(&filter->keep[i], (float)obs_data_get_double(settings, kept[i]));
	}
	atomic_store(&filter->tints[0], (uint32_t)obs_data_get_int(settings, "color1"));
	atomic_store(&filter->tints[1], (uint32_t)obs_data_get_int(settings, "color2"));
	atomic_store(&filter->tints[2], (uint32_t)obs_data_get_int(settings, "color3"));
	NSString *path = @(obs_data_get_string(settings, "model")), *function = @(obs_data_get_string(settings, "size"));
	dispatch_async(filter->queue, ^{
		[filter load:path function:function];
	});
}

static void *filter_create(obs_data_t *settings, obs_source_t *source)
{
	TrailsFilter *filter = [TrailsFilter new];
	filter->source = source;
	char *path = obs_module_file("rgb_trails.effect");
	char *text = path ? os_quick_read_utf8_file(path) : NULL;
	char *error = NULL;
	obs_enter_graphics();
	// From its text, without the file's name: an effect made from a file is kept by OBS under that name for as
	// long as it runs, is handed to every filter added later, and is not freed when a filter is removed.
	filter->effect = text ? gs_effect_create(text, NULL, &error) : NULL;
	obs_leave_graphics();
	if (!filter->effect)
		blog(LOG_ERROR, "[depth-rgb-trails] cannot load rgb_trails.effect: %s", error ? error : "no such file");
	bfree(path);
	bfree(text);
	bfree(error);
	// The look that was saved is not applied again: what was changed after choosing it stays.
	snprintf(filter->look, sizeof(filter->look), "%s", obs_data_get_string(settings, "look"));
	filter->pulseSeen = (int)obs_data_get_int(settings, "pulse");
	filter_update((__bridge void *)filter, settings);
	filter->eased[0] = atomic_load(&filter->outline); // what is drawn starts at what is set
	filter->eased[1] = atomic_load(&filter->rim);
	filter->eased[2] = atomic_load(&filter->glow);
	return (__bridge_retained void *)filter;
}

static void filter_destroy(void *data)
{
	TrailsFilter *filter = (__bridge_transfer TrailsFilter *)data;
	dispatch_sync(filter->queue, ^{ // after the frame in flight
		[filter unload];
	});
	dispatch_sync(filter->eyes, ^{
	});
	obs_enter_graphics();
	gs_effect_destroy(filter->effect);
	gs_texrender_destroy(filter->picture);
	for (int i = 0; i < RING; i++)
		gs_texrender_destroy(filter->ring[i]);
	gs_stagesurface_destroy(filter->stage);
	gs_texture_destroy(filter->maskTexture);
	gs_texture_destroy(filter->peopleTexture);
	obs_leave_graphics();
}

static void filter_tick(void *data, float seconds)
{
	TrailsFilter *filter = (__bridge TrailsFilter *)data;
	filter->clock += seconds;
	filter->fresh = YES;
	// The opacity eases to its setting in about a tenth of a second: a value that a program sends ten times a
	// second, to follow music, does not step.
	// Movement raises them too, as far as `motion` says: a tenth of the foreground changing is a little, a third is all.
	const float moved = fminf(1.0f, fmaxf(0.0f, (atomic_load(&filter->moving) - 0.08f) / 0.25f));
	filter->stir += (moved - filter->stir) * (1.0f - expf(-seconds / (moved > filter->stir ? 0.05f : 0.6f)));
	const float want = fmaxf(atomic_load(&filter->opacity), atomic_load(&filter->motion) * filter->stir);
	filter->shown += (want - filter->shown) * (1.0f - expf(-seconds / 0.08f));
	// The outline's settings ease too, in about half a second: a new look is a handover, not a cut. An outline
	// that is in the air keeps the growth and the width it left with.
	float part = 1.0f - expf(-seconds / 0.15f);
	filter->eased[0] += (atomic_load(&filter->outline) - filter->eased[0]) * part;
	filter->eased[1] += (atomic_load(&filter->rim) - filter->eased[1]) * part;
	filter->eased[2] += (atomic_load(&filter->glow) - filter->eased[2]) * part;
}

static void filter_render(void *data, gs_effect_t *unused)
{
	[(__bridge TrailsFilter *)data render];
}

static void filter_defaults(obs_data_t *settings)
{
	obs_data_set_default_double(settings, "cutoff", 1.0);
	obs_data_set_default_int(settings, "delay", 150);
	obs_data_set_default_double(settings, "opacity", 0.6);
	obs_data_set_default_double(settings, "blur", 0.0);
	obs_data_set_default_double(settings, "outline", 0.0);
	obs_data_set_default_double(settings, "width", 1.5);
	obs_data_set_default_double(settings, "glow", 0.4);
	obs_data_set_default_double(settings, "still", 1.0);
	obs_data_set_default_bool(settings, "people", false);
	obs_data_set_default_double(settings, "motion", 0.0);
	obs_data_set_default_string(settings, "look", "");
	obs_data_set_default_double(settings, "zoom", 0.0);
	obs_data_set_default_double(settings, "life", 1.2);
	obs_data_set_default_double(settings, "every", 0.5);
	obs_data_set_default_double(settings, "left", 0.0);
	obs_data_set_default_double(settings, "top", 0.0);
	obs_data_set_default_double(settings, "right", 1.0);
	obs_data_set_default_double(settings, "bottom", 1.0);
	obs_data_set_default_int(settings, "color1", 0xFF0000FF); // red, blue, green
	obs_data_set_default_int(settings, "color2", 0xFFFF0000);
	obs_data_set_default_int(settings, "color3", 0xFF00FF00);
}

static bool look_chosen(obs_properties_t *properties, obs_property_t *property, obs_data_t *settings)
{
	apply_look(settings);
	return true; // show the values it wrote
}

static obs_properties_t *filter_properties(void *unused)
{
	obs_properties_t *properties = obs_properties_create();
	obs_properties_add_path(properties, "model", "Model (.mlpackage)", OBS_PATH_FILE,
				"Core ML model (*.mlpackage *.mlmodelc *.json)", NULL);
	obs_property_t *size = obs_properties_add_list(properties, "size", "Model input size", OBS_COMBO_TYPE_LIST,
						       OBS_COMBO_FORMAT_STRING);
	obs_property_list_add_string(size, "The model's default", "");
	// The sizes of the packages Apple publishes; a package exported at one size only has its default.
	for (NSString *name in @[@"640x360", @"854x480", @"896x512", @"1138x640", @"1280x720"])
		obs_property_list_add_string(size, name.UTF8String, [@"res_" stringByAppendingString:name].UTF8String);
	obs_properties_add_float_slider(properties, "cutoff", "Foreground ends at (approximate meters)", 0.2, 10.0, 0.05);
	obs_properties_add_int_slider(properties, "delay", "Delay between layers (ms)", 20, 500, 10);
	obs_properties_add_float_slider(properties, "opacity", "Layer opacity (0 hides the layers)", 0.0, 1.0, 0.05);
	obs_properties_add_float_slider(properties, "motion", "Movement shows the layers too, up to (0: off)", 0.0, 1.0, 0.05);
	obs_properties_add_color(properties, "color1", "Color of the first layer");
	obs_properties_add_color(properties, "color2", "Color of the second layer");
	obs_properties_add_color(properties, "color3", "Color of the third layer");
	obs_property_t *look = obs_properties_add_list(properties, "look", "Look", OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_STRING);
	obs_property_list_add_string(look, "As set below", "");
	for (size_t i = 0; i < sizeof(looks) / sizeof(*looks); i++)
		obs_property_list_add_string(look, looks[i].label, looks[i].name);
	obs_property_set_modified_callback(look, look_chosen);
	obs_properties_add_float_slider(properties, "outline", "Outlines (0: filled layers, 1: outlines only)", 0.0, 1.0, 0.05);
	obs_properties_add_float_slider(properties, "width", "Outline width", 0.25, 4.0, 0.05);
	obs_properties_add_float_slider(properties, "glow", "Light around an outline", 0.0, 1.0, 0.05);
	obs_properties_add_float_slider(properties, "still", "Outline what stands still too (0: only what moves)", 0.0, 1.0, 0.05);
	obs_properties_add_bool(properties, "people", "Layers for people only (not for a desk or a wall that is nearer than the cutoff)");
	obs_properties_add_float_slider(properties, "zoom", "Outlines fly off: how much they grow (0: none; below 0 they shrink)", -0.9, 2.0, 0.05);
	obs_properties_add_float_slider(properties, "life", "A flying outline lasts (seconds)", 0.3, 2.5, 0.1);
	obs_properties_add_float_slider(properties, "every", "One flies off every (seconds; 0: only when a program says)", 0.0, 3.0, 0.1);
	obs_properties_add_float_slider(properties, "left", "Layers from the left edge at", 0.0, 1.0, 0.01);
	obs_properties_add_float_slider(properties, "right", "Layers to the right edge at", 0.0, 1.0, 0.01);
	obs_properties_add_float_slider(properties, "top", "Layers from the top edge at", 0.0, 1.0, 0.01);
	obs_properties_add_float_slider(properties, "bottom", "Layers to the bottom edge at", 0.0, 1.0, 0.01);
	obs_properties_add_float_slider(properties, "blur", "Background blur (0 is off)", 0.0, 4.0, 0.25);
	obs_properties_add_float_slider(properties, "keep_left", "Never blurred: from the left edge at", 0.0, 1.0, 0.01);
	obs_properties_add_float_slider(properties, "keep_right", "Never blurred: to the right edge at (0: no such part)", 0.0, 1.0, 0.01);
	obs_properties_add_float_slider(properties, "keep_top", "Never blurred: from the top edge at", 0.0, 1.0, 0.01);
	obs_properties_add_float_slider(properties, "keep_bottom", "Never blurred: to the bottom edge at", 0.0, 1.0, 0.01);
	return properties;
}

bool obs_module_load(void)
{
	static struct obs_source_info info = {
		.id = "depth_rgb_trails",
		.type = OBS_SOURCE_TYPE_FILTER,
		.output_flags = OBS_SOURCE_VIDEO,
		.get_name = filter_name,
		.create = filter_create,
		.destroy = filter_destroy,
		.update = filter_update,
		.get_defaults = filter_defaults,
		.get_properties = filter_properties,
		.video_tick = filter_tick,
		.video_render = filter_render,
	};
	obs_register_source(&info);
	return true;
}
