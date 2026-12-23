use crate::state::*;
use bytemuck::cast_slice;
use wgpu::util::DeviceExt;

pub const NB: usize = 9;

pub struct GpuCtx {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    pub backend_name: String,
    pub has_timestamps: bool,
    pub timestamp_period_ns: f32,
    pub part_buf: wgpu::Buffer,
    pub tab_buf: wgpu::Buffer,
    pub mat_pipe: wgpu::ComputePipeline,
    pub adv_pipe: wgpu::ComputePipeline,
    pub nv12_pipe: wgpu::ComputePipeline,
    pub ground_pipe: wgpu::RenderPipeline,
    pub blit_pipe: wgpu::RenderPipeline,
    pub ribbon_pipe: wgpu::RenderPipeline,
    pub ring_pipe: wgpu::RenderPipeline,
    pub halo_pipe: wgpu::RenderPipeline,
    pub glass_pipe: wgpu::RenderPipeline,
    pub bright_pipe: wgpu::RenderPipeline,
    pub down_pipe: wgpu::RenderPipeline,
    pub up_pipe: wgpu::RenderPipeline,
    pub tone_pipe: wgpu::RenderPipeline,
    pub ring_tone_pipe: wgpu::RenderPipeline,
    pub ring_lens_pipe: wgpu::RenderPipeline,
    pub glass_layer_pipe: wgpu::RenderPipeline,
    pub gather_pipe: wgpu::RenderPipeline,
    pub linear_samp: wgpu::Sampler,
    pub k_one_buf: wgpu::Buffer,
    pub k_last_buf: wgpu::Buffer,
    pub pick_after_buf: wgpu::Buffer,
    pub pick_before_buf: wgpu::Buffer,
    pub n_total: u32,
    pub n_ring_trails: u32,
}

pub struct FrameSlot {
    pub u_buf: wgpu::Buffer,
    pub t_buf: wgpu::Buffer,
    pub pt_buf: wgpu::Buffer,
    pub ru_buf: wgpu::Buffer,
    pub ru_ring_buf: wgpu::Buffer,
    pub ru_lens_buf: wgpu::Buffer,
    pub ru_layer_buf: wgpu::Buffer,
    pub ru_core_buf: wgpu::Buffer,
    pub su_buf: wgpu::Buffer,
    pub ring_buf: wgpu::Buffer,
    pub halo_buf: wgpu::Buffer,
    pub hdr_view: wgpu::TextureView,
    pub cov_tex: wgpu::Texture,
    pub cov_view: wgpu::TextureView,
    pub ground_view: wgpu::TextureView,
    pub lens_tex_views: [wgpu::TextureView; 2],
    pub lens_out_views: [wgpu::TextureView; 2],
    pub bl_views: Vec<wgpu::TextureView>,
    pub ldr_tex: wgpu::Texture,
    pub ldr_view: wgpu::TextureView,
    pub nv12_buf: wgpu::Buffer,
    pub readback_buf: wgpu::Buffer,
    pub readback_bytes: usize,
    pub bgra_padded_bpr: u32,
    pub mat_bg: wgpu::BindGroup,
    pub rib_pts_bg: wgpu::BindGroup,
    pub rib_layer_bg: wgpu::BindGroup,
    pub ring_bg: wgpu::BindGroup,
    pub ring_lens_pts_bg: wgpu::BindGroup,
    pub ring_lens_tex_bgs: [wgpu::BindGroup; 2],
    pub rib_halo_bg: wgpu::BindGroup,
    pub rib_halo_lens_bg: wgpu::BindGroup,
    pub stage_bg: wgpu::BindGroup,
    pub stage_glass_bg: wgpu::BindGroup,
    pub stage_glass_layer_bgs: [wgpu::BindGroup; 2],
    pub blit_bg: wgpu::BindGroup,
    pub blit_lens_out_bgs: [wgpu::BindGroup; 2],
    pub gather_bgs: [wgpu::BindGroup; 2],
    pub bright_bg: wgpu::BindGroup,
    pub down_bgs: Vec<wgpu::BindGroup>,
    pub up_bgs: Vec<wgpu::BindGroup>,
    pub tone_bg: wgpu::BindGroup,
    pub ring_tone_pts_bg: wgpu::BindGroup,
    pub ring_tone_core_pts_bg: wgpu::BindGroup,
    pub ring_tone_tex_bg: wgpu::BindGroup,
    pub nv12_bg: wgpu::BindGroup,
    pub ts_query_set: Option<wgpu::QuerySet>,
    pub ts_resolve_buf: Option<wgpu::Buffer>,
    pub ts_readback_buf: Option<wgpu::Buffer>,
    pub host_u: Vec<f32>,
    pub host_t: Vec<u32>,
    pub host_ring: Vec<TrailPoint>,
    pub host_halo: Vec<TrailPoint>,
}

fn make_tex(device: &wgpu::Device, w: u32, h: u32, fmt: wgpu::TextureFormat, copy_src: bool) -> (wgpu::Texture, wgpu::TextureView) {
    let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
    if copy_src {
        usage |= wgpu::TextureUsages::COPY_SRC;
    }
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: fmt,
        usage,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn blend_state(mode: u32) -> Option<wgpu::BlendState> {
    use wgpu::{BlendComponent, BlendFactor, BlendOperation, BlendState};
    let alpha_keep = BlendComponent {
        src_factor: BlendFactor::Zero,
        dst_factor: BlendFactor::One,
        operation: BlendOperation::Add,
    };
    match mode {
        1 => Some(BlendState {
            color: BlendComponent {
                src_factor: BlendFactor::SrcAlpha,
                dst_factor: BlendFactor::OneMinusSrcAlpha,
                operation: BlendOperation::Add,
            },
            alpha: BlendComponent {
                src_factor: BlendFactor::Zero,
                dst_factor: BlendFactor::OneMinusSrcAlpha,
                operation: BlendOperation::Add,
            },
        }),
        2 => Some(BlendState {
            color: BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::One,
                operation: BlendOperation::Add,
            },
            alpha: alpha_keep,
        }),
        3 => Some(BlendState {
            color: BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::SrcAlpha,
                operation: BlendOperation::Add,
            },
            alpha: BlendComponent {
                src_factor: BlendFactor::Zero,
                dst_factor: BlendFactor::SrcAlpha,
                operation: BlendOperation::Add,
            },
        }),
        4 => Some(BlendState {
            color: BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::Constant,
                operation: BlendOperation::Add,
            },
            alpha: alpha_keep,
        }),
        5 => Some(BlendState {
            color: BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::OneMinusSrc,
                operation: BlendOperation::Add,
            },
            alpha: BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::OneMinusSrcAlpha,
                operation: BlendOperation::Add,
            },
        }),
        _ => None,
    }
}

fn make_render_pipe(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    vs: &str,
    fs: &str,
    fmt: wgpu::TextureFormat,
    blend_mode: u32,
    topo: wgpu::PrimitiveTopology,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(fs),
        layout: None,
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(vs),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(fs),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: fmt,
                blend: blend_state(blend_mode),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: topo,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

impl GpuCtx {
    pub fn init(part_bytes: &[u8], tab_bytes: &[u8], n_total: u32, bloom_last: f32) -> (Self, f64, String) {
        let t0 = std::time::Instant::now();
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .expect("no Vulkan/Metal GPU adapter found");

        let info = adapter.get_info();
        let has_ts = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let mut req_feat = wgpu::Features::empty();
        if has_ts {
            req_feat |= wgpu::Features::TIMESTAMP_QUERY;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("softspace_film_port"),
                required_features: req_feat,
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("request_device failed");

        // the aquarius-legacy module is the text of shaders.wgsl ahead of the drsp1 marker
        let wgsl_src = include_str!("shaders.wgsl").split_once(D1_WGSL_MARKER).expect("drsp1 module marker").0;
        let spec_sha = sha256_hex(wgsl_src.as_bytes());
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("softspace_shaders"),
            source: wgpu::ShaderSource::Wgsl(wgsl_src.into()),
        });

        let make_cp = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let mat_pipe = make_cp("materialize");
        let adv_pipe = make_cp("advance");
        let nv12_pipe = make_cp("bgra_to_nv12");

        let hdr_fmt = wgpu::TextureFormat::Rgba16Float;
        let cov_fmt = wgpu::TextureFormat::Rg16Float;
        let ldr_fmt = wgpu::TextureFormat::Bgra8Unorm;
        let tri = wgpu::PrimitiveTopology::TriangleList;
        let strip = wgpu::PrimitiveTopology::TriangleStrip;

        let ground_pipe = make_render_pipe(&device, &shader, "fs_vs", "ground_fs", hdr_fmt, 0, tri);
        let blit_pipe = make_render_pipe(&device, &shader, "fs_vs", "blit_fs", hdr_fmt, 0, tri);
        let ribbon_pipe = make_render_pipe(&device, &shader, "ribbon_vs", "ribbon_fs", hdr_fmt, 1, strip);
        let ring_pipe = make_render_pipe(&device, &shader, "ring_vs", "ring_fs", cov_fmt, 5, strip);
        let halo_pipe = make_render_pipe(&device, &shader, "ring_vs", "halo_fs", hdr_fmt, 2, strip);
        let glass_pipe = make_render_pipe(&device, &shader, "glass_vs", "glass_fs", hdr_fmt, 3, strip);
        let bright_pipe = make_render_pipe(&device, &shader, "fs_vs", "bright_fs", hdr_fmt, 0, tri);
        let down_pipe = make_render_pipe(&device, &shader, "fs_vs", "down_fs", hdr_fmt, 0, tri);
        let up_pipe = make_render_pipe(&device, &shader, "fs_vs", "up_fs", hdr_fmt, 4, tri);
        let tone_pipe = make_render_pipe(&device, &shader, "fs_vs", "tone_fs", ldr_fmt, 0, tri);
        let ring_tone_pipe = make_render_pipe(&device, &shader, "ring_vs", "ring_tone_fs", ldr_fmt, 0, strip);
        let ring_lens_pipe = make_render_pipe(&device, &shader, "ring_vs", "ring_lens_fs", cov_fmt, 5, strip);
        let glass_layer_pipe = make_render_pipe(&device, &shader, "glass_vs", "glass_layer_fs", hdr_fmt, 3, strip);
        let gather_pipe = make_render_pipe(&device, &shader, "fs_vs", "gather_fs", hdr_fmt, 0, tri);

        let linear_samp = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let part_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("parts"),
            contents: part_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let tab_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("tables"),
            contents: tab_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });
        let k_one_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("k_one"),
            contents: cast_slice(&[1.0f32, 0.0, 0.0, 0.0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let k_last_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("k_last"),
            contents: cast_slice(&[bloom_last, 0.0, 0.0, 0.0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let pick_after_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pick_after"),
            contents: cast_slice(&[0.0f32, 0.0, 0.0, 0.0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let pick_before_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pick_before"),
            contents: cast_slice(&[1.0f32, 0.0, 0.0, 0.0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let ts_period = queue.get_timestamp_period();
        let compile_s = t0.elapsed().as_secs_f64();
        let ctx = Self {
            device,
            queue,
            adapter_name: info.name,
            backend_name: format!("{:?}", info.backend),
            has_timestamps: has_ts,
            timestamp_period_ns: ts_period,
            part_buf,
            tab_buf,
            mat_pipe,
            adv_pipe,
            nv12_pipe,
            ground_pipe,
            blit_pipe,
            ribbon_pipe,
            ring_pipe,
            halo_pipe,
            glass_pipe,
            bright_pipe,
            down_pipe,
            up_pipe,
            tone_pipe,
            ring_tone_pipe,
            ring_lens_pipe,
            glass_layer_pipe,
            gather_pipe,
            linear_samp,
            k_one_buf,
            k_last_buf,
            pick_after_buf,
            pick_before_buf,
            n_total,
            n_ring_trails: (NV * RING_TRAILS) as u32,
        };
        (ctx, compile_s, spec_sha)
    }

    pub fn make_slot(&self, w: u32, h: u32, use_nv12: bool) -> FrameSlot {
        let mk_buf = |size: u64, usage: wgpu::BufferUsages| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let u_buf = mk_buf((U_COUNT * 4) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let t_buf = mk_buf((T_COUNT * 4) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let n_pts = self.n_total as usize * K;
        let pt_buf = mk_buf((n_pts * std::mem::size_of::<TrailPoint>()) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let ru_sz = std::mem::size_of::<RenderU>() as u64;
        let ru_buf = mk_buf(ru_sz, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let ru_ring_buf = mk_buf(ru_sz, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let ru_lens_buf = mk_buf(ru_sz, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let ru_layer_buf = mk_buf(ru_sz, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let ru_core_buf = mk_buf(ru_sz, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let su_buf = mk_buf(std::mem::size_of::<StageU>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let ring_bytes = (self.n_ring_trails as usize * K * std::mem::size_of::<TrailPoint>()) as u64;
        let ring_buf = mk_buf(ring_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let halo_buf = mk_buf(ring_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);

        let hdr_fmt = wgpu::TextureFormat::Rgba16Float;
        let (_, hdr_view) = make_tex(&self.device, w, h, hdr_fmt, false);
        let (cov_tex, cov_view) = make_tex(&self.device, w, h, wgpu::TextureFormat::Rg16Float, true);
        let (_, ground_view) = make_tex(&self.device, (w / 4).max(1), (h / 4).max(1), hdr_fmt, false);
        let lw0 = (w / 2).max(1);
        let lh0 = (h / 2).max(1);
        let lw1 = (w / 4).max(1);
        let lh1 = (h / 4).max(1);
        let (_, lens_tex_v0) = make_tex(&self.device, lw0, lh0, hdr_fmt, false);
        let (_, lens_tex_v1) = make_tex(&self.device, lw1, lh1, hdr_fmt, false);
        let (_, lens_out_v0) = make_tex(&self.device, lw0, lh0, hdr_fmt, false);
        let (_, lens_out_v1) = make_tex(&self.device, lw1, lh1, hdr_fmt, false);
        let lens_tex_views = [lens_tex_v0, lens_tex_v1];
        let lens_out_views = [lens_out_v0, lens_out_v1];
        let lay_buf0 = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lay0"),
            contents: cast_slice(&[1.0f32 / lw0 as f32, 1.0f32 / lh0 as f32, 0.0, 0.0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let lay_buf1 = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lay1"),
            contents: cast_slice(&[1.0f32 / lw1 as f32, 1.0f32 / lh1 as f32, 0.0, 0.0]),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let mut bl_views = Vec::with_capacity(NB);
        for i in 0..NB {
            let (_, v) = make_tex(&self.device, (w >> (i + 1)).max(1), (h >> (i + 1)).max(1), hdr_fmt, false);
            bl_views.push(v);
        }
        let (ldr_tex, ldr_view) = make_tex(&self.device, w, h, wgpu::TextureFormat::Bgra8Unorm, true);

        let nv12_bytes = (w as usize) * (h as usize) * 3 / 2;
        let nv12_buf = mk_buf(nv12_bytes as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let bgra_padded_bpr = ((w * 4 + 255) / 256) * 256;
        let bgra_bytes = (bgra_padded_bpr as usize) * (h as usize);
        let readback_bytes = if use_nv12 { nv12_bytes } else { bgra_bytes };
        let readback_buf = mk_buf(readback_bytes as u64, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);

        let mat_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.mat_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.part_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.tab_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: u_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: t_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: pt_buf.as_entire_binding() },
            ],
        });
        let mk_rib_bg = |pipe: &wgpu::RenderPipeline, pbuf: &wgpu::Buffer, rbuf: &wgpu::Buffer| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: pbuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: rbuf.as_entire_binding() },
                ],
            })
        };
        let rib_pts_bg = mk_rib_bg(&self.ribbon_pipe, &pt_buf, &ru_buf);
        let rib_layer_bg = mk_rib_bg(&self.ribbon_pipe, &pt_buf, &ru_layer_buf);
        let ring_bg = mk_rib_bg(&self.ring_pipe, &ring_buf, &ru_ring_buf);
        let ring_lens_pts_bg = mk_rib_bg(&self.ring_lens_pipe, &ring_buf, &ru_core_buf);
        let ring_lens_tex_bgs = [
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.ring_lens_pipe.get_bind_group_layout(1),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.linear_samp) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&lens_out_views[0]) },
                ],
            }),
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.ring_lens_pipe.get_bind_group_layout(1),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.linear_samp) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&lens_out_views[1]) },
                ],
            }),
        ];
        let rib_halo_bg = mk_rib_bg(&self.halo_pipe, &halo_buf, &ru_ring_buf);
        let rib_halo_lens_bg = mk_rib_bg(&self.halo_pipe, &halo_buf, &ru_lens_buf);
        let ring_tone_pts_bg = mk_rib_bg(&self.ring_tone_pipe, &ring_buf, &ru_ring_buf);
        let ring_tone_core_pts_bg = mk_rib_bg(&self.ring_tone_pipe, &ring_buf, &ru_core_buf);

        let stage_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.ground_pipe.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: su_buf.as_entire_binding() }],
        });
        let stage_glass_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.glass_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: su_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.pick_after_buf.as_entire_binding() },
            ],
        });
        let stage_glass_layer_bgs = [
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.glass_layer_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: su_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.pick_before_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: lay_buf0.as_entire_binding() },
                ],
            }),
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.glass_layer_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: su_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.pick_before_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: lay_buf1.as_entire_binding() },
                ],
            }),
        ];

        let blit_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.blit_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.linear_samp) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&ground_view) },
            ],
        });
        let blit_lens_out_bgs = [
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.blit_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.linear_samp) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&lens_out_views[0]) },
                ],
            }),
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.blit_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.linear_samp) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&lens_out_views[1]) },
                ],
            }),
        ];
        let gather_bgs = [
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.gather_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&lens_tex_views[0]) },
                    wgpu::BindGroupEntry { binding: 3, resource: ru_layer_buf.as_entire_binding() },
                ],
            }),
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.gather_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&lens_tex_views[1]) },
                    wgpu::BindGroupEntry { binding: 3, resource: ru_layer_buf.as_entire_binding() },
                ],
            }),
        ];
        let bright_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bright_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.linear_samp) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&cov_view) },
                wgpu::BindGroupEntry { binding: 3, resource: ru_buf.as_entire_binding() },
            ],
        });
        let mut down_bgs = Vec::with_capacity(NB - 1);
        for i in 1..NB {
            down_bgs.push(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.down_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.linear_samp) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&bl_views[i - 1]) },
                ],
            }));
        }
        let mut up_bgs = Vec::with_capacity(NB - 1);
        for i in 1..NB {
            let kbuf = if i == NB - 1 { &self.k_last_buf } else { &self.k_one_buf };
            up_bgs.push(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.up_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.linear_samp) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&bl_views[i]) },
                    wgpu::BindGroupEntry { binding: 4, resource: kbuf.as_entire_binding() },
                ],
            }));
        }
        let tone_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.tone_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.linear_samp) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&bl_views[0]) },
                wgpu::BindGroupEntry { binding: 3, resource: ru_buf.as_entire_binding() },
            ],
        });
        let ring_tone_tex_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.ring_tone_pipe.get_bind_group_layout(1),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.linear_samp) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hdr_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&bl_views[0]) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&cov_view) },
            ],
        });
        let nv12_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.nv12_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&ldr_view) },
                wgpu::BindGroupEntry { binding: 1, resource: nv12_buf.as_entire_binding() },
            ],
        });

        let (ts_query_set, ts_resolve_buf, ts_readback_buf) = if self.has_timestamps {
            let qs = self.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: None,
                ty: wgpu::QueryType::Timestamp,
                count: 2,
            });
            let rbuf = mk_buf(16, wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
            let sbuf = mk_buf(16, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
            (Some(qs), Some(rbuf), Some(sbuf))
        } else {
            (None, None, None)
        };

        FrameSlot {
            u_buf, t_buf, pt_buf, ru_buf, ru_ring_buf, ru_lens_buf, ru_layer_buf, ru_core_buf, su_buf, ring_buf, halo_buf,
            hdr_view, cov_tex, cov_view, ground_view, lens_tex_views, lens_out_views, bl_views, ldr_tex, ldr_view, nv12_buf, readback_buf, readback_bytes, bgra_padded_bpr,
            mat_bg, rib_pts_bg, rib_layer_bg, ring_bg, ring_lens_pts_bg, ring_lens_tex_bgs, rib_halo_bg, rib_halo_lens_bg,
            stage_bg, stage_glass_bg, stage_glass_layer_bgs, blit_bg, blit_lens_out_bgs, gather_bgs, bright_bg,
            down_bgs, up_bgs, tone_bg, ring_tone_pts_bg, ring_tone_core_pts_bg, ring_tone_tex_bg, nv12_bg,
            ts_query_set, ts_resolve_buf, ts_readback_buf,
            host_u: vec![0.0f32; U_COUNT],
            host_t: vec![0u32; T_COUNT],
            host_ring: vec![bytemuck::Zeroable::zeroed(); self.n_ring_trails as usize * K],
            host_halo: vec![bytemuck::Zeroable::zeroed(); self.n_ring_trails as usize * K],
        }
    }

    pub fn submit_frame(
        &self,
        slot: &mut FrameSlot,
        c: &Consts,
        rm: &RingModes,
        cams: &[Camera],
        frame: usize,
        a: &Args,
        use_nv12: bool,
        do_readback: bool,
    ) -> LensState {
        let cam = &cams[frame];
        fill_frame(c, rm, cam, frame, &mut slot.host_u, &mut slot.host_t);
        self.queue.write_buffer(&slot.u_buf, 0, cast_slice(&slot.host_u));
        self.queue.write_buffer(&slot.t_buf, 0, cast_slice(&slot.host_t));
        let pack = build_render_u(c, cams, frame, a);
        self.queue.write_buffer(&slot.ru_buf, 0, bytemuck::bytes_of(&pack.ru));
        self.queue.write_buffer(&slot.ru_ring_buf, 0, bytemuck::bytes_of(&pack.ru_ring));
        self.queue.write_buffer(&slot.ru_lens_buf, 0, bytemuck::bytes_of(&pack.ru_lens));
        self.queue.write_buffer(&slot.ru_layer_buf, 0, bytemuck::bytes_of(&pack.ru_layer));
        self.queue.write_buffer(&slot.ru_core_buf, 0, bytemuck::bytes_of(&pack.ru_core));

        if a.stage {
            let core_col = [76.0, 76.0 * 0.93, 76.0 * 0.78];
            let halo_col = [2.0 * 2.2, 2.0 * 2.2 * 0.34, 2.0 * 2.2 * 0.02];
            fill_rings(c, cam, &mut slot.host_ring, CORE_TUBE, core_col);
            fill_rings(c, cam, &mut slot.host_halo, SLEEVE_TUBE, halo_col);
            self.queue.write_buffer(&slot.ring_buf, 0, cast_slice(&slot.host_ring));
            self.queue.write_buffer(&slot.halo_buf, 0, cast_slice(&slot.host_halo));
            let su = fill_stage(c, rm, cam, frame, a, &pack.shell_b, &pack.chan_bf);
            self.queue.write_buffer(&slot.su_buf, 0, bytemuck::bytes_of(&su));
        }

        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });

        // 1. materialize compute (start GPU timestamp here if supported)
        {
            let ts_writes = slot.ts_query_set.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: None,
            });
            let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("materialize"),
                timestamp_writes: ts_writes,
            });
            cp.set_pipeline(&self.mat_pipe);
            cp.set_bind_group(0, &slot.mat_bg, &[]);
            cp.dispatch_workgroups((self.n_total + 63) / 64, 1, 1);
        }

        let clear_op = wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }),
            store: wgpu::StoreOp::Store,
        };
        let clear_zero_op = wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 0.0 }),
            store: wgpu::StoreOp::Store,
        };
        let load_op = wgpu::Operations {
            load: wgpu::LoadOp::Load,
            store: wgpu::StoreOp::Store,
        };

        // 2. quarter-res ground
        if a.stage {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ground"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &slot.ground_view,
                    resolve_target: None,
                    ops: clear_op,
                })],
                ..Default::default()
            });
            rp.set_pipeline(&self.ground_pipe);
            rp.set_bind_group(0, &slot.stage_bg, &[]);
            rp.draw(0..3, 0..1);
        }

        // 2b. core ring cover target (RG16Float, cleared to 0) — vessels after the lens
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ring_cover"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &slot.cov_view,
                    resolve_target: None,
                    ops: clear_zero_op,
                })],
                ..Default::default()
            });
            if a.stage {
                rp.set_pipeline(&self.ring_pipe);
                rp.set_bind_group(0, &slot.ring_bg, &[]);
                rp.draw(0..22, 0..self.n_ring_trails);
            }
        }

        // 2c. layer before the lens (1/2 or 1/4 size), disc gather, and cores before the lens
        if pack.any_b {
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("lens_layer"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &slot.lens_tex_views[pack.li],
                        resolve_target: None,
                        ops: clear_op,
                    })],
                    ..Default::default()
                });
                if a.stage {
                    rp.set_pipeline(&self.blit_pipe);
                    rp.set_bind_group(0, &slot.blit_bg, &[]);
                    rp.draw(0..3, 0..1);
                }
                if pack.trails_b {
                    rp.set_pipeline(&self.ribbon_pipe);
                    rp.set_bind_group(0, &slot.rib_layer_bg, &[]);
                    rp.draw(0..22, 0..self.n_total);
                }
                if a.stage && pack.mask_b != 0 {
                    rp.set_pipeline(&self.halo_pipe);
                    rp.set_bind_group(0, &slot.rib_halo_lens_bg, &[]);
                    rp.draw(0..22, 0..self.n_ring_trails);
                }
                if a.stage && pack.n_glass_b != 0 {
                    rp.set_pipeline(&self.glass_layer_pipe);
                    rp.set_bind_group(0, &slot.stage_glass_layer_bgs[pack.li], &[]);
                    rp.draw(0..4, 0..24);
                }
            }
            {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("lens_gather"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &slot.lens_out_views[pack.li],
                        resolve_target: None,
                        ops: clear_op,
                    })],
                    ..Default::default()
                });
                rp.set_pipeline(&self.gather_pipe);
                rp.set_bind_group(0, &slot.gather_bgs[pack.li], &[]);
                rp.draw(0..3, 0..1);
            }
            if a.stage && pack.mask_b != 0 {
                let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ring_lens_cover"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &slot.cov_view,
                        resolve_target: None,
                        ops: load_op,
                    })],
                    ..Default::default()
                });
                rp.set_pipeline(&self.ring_lens_pipe);
                rp.set_bind_group(0, &slot.ring_lens_pts_bg, &[]);
                rp.set_bind_group(1, &slot.ring_lens_tex_bgs[pack.li], &[]);
                rp.draw(0..22, 0..self.n_ring_trails);
            }
        }

        // 3. main HDR pass: blit gathered layer or ground, ribbons (if not before lens), halos, glass (after lens)
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("hdr_main"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &slot.hdr_view,
                    resolve_target: None,
                    ops: clear_op,
                })],
                ..Default::default()
            });
            if pack.any_b || a.stage {
                rp.set_pipeline(&self.blit_pipe);
                rp.set_bind_group(0, if pack.any_b { &slot.blit_lens_out_bgs[pack.li] } else { &slot.blit_bg }, &[]);
                rp.draw(0..3, 0..1);
            }
            if !pack.trails_b {
                rp.set_pipeline(&self.ribbon_pipe);
                rp.set_bind_group(0, &slot.rib_pts_bg, &[]);
                rp.draw(0..22, 0..self.n_total);
            }
            if a.stage {
                rp.set_pipeline(&self.halo_pipe);
                rp.set_bind_group(0, &slot.rib_halo_bg, &[]);
                rp.draw(0..22, 0..self.n_ring_trails);
                rp.set_pipeline(&self.glass_pipe);
                rp.set_bind_group(0, &slot.stage_glass_bg, &[]);
                rp.draw(0..4, 0..24);
            }
        }

        // 4. bloom bright + down + up
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bright"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &slot.bl_views[0],
                    resolve_target: None,
                    ops: clear_op,
                })],
                ..Default::default()
            });
            rp.set_pipeline(&self.bright_pipe);
            rp.set_bind_group(0, &slot.bright_bg, &[]);
            rp.draw(0..3, 0..1);
        }
        for i in 1..NB {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("down"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &slot.bl_views[i],
                    resolve_target: None,
                    ops: clear_op,
                })],
                ..Default::default()
            });
            rp.set_pipeline(&self.down_pipe);
            rp.set_bind_group(0, &slot.down_bgs[i - 1], &[]);
            rp.draw(0..3, 0..1);
        }
        for i in (1..NB).rev() {
            let dst_w = a.bloom_w[i - 1] as f64;
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("up"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &slot.bl_views[i - 1],
                    resolve_target: None,
                    ops: load_op,
                })],
                ..Default::default()
            });
            rp.set_pipeline(&self.up_pipe);
            rp.set_bind_group(0, &slot.up_bgs[i - 1], &[]);
            rp.set_blend_constant(wgpu::Color { r: dst_w, g: dst_w, b: dst_w, a: 1.0 });
            rp.draw(0..3, 0..1);
        }

        // 5. tone map to BGRA8Unorm
        {
            let ts_writes = if !use_nv12 {
                slot.ts_query_set.as_ref().map(|qs| wgpu::RenderPassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: None,
                    end_of_pass_write_index: Some(1),
                })
            } else {
                None
            };
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("tone"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &slot.ldr_view,
                    resolve_target: None,
                    ops: clear_op,
                })],
                timestamp_writes: ts_writes,
                ..Default::default()
            });
            rp.set_pipeline(&self.tone_pipe);
            rp.set_bind_group(0, &slot.tone_bg, &[]);
            rp.draw(0..3, 0..1);
            if a.stage {
                rp.set_pipeline(&self.ring_tone_pipe);
                rp.set_bind_group(0, &slot.ring_tone_pts_bg, &[]);
                rp.set_bind_group(1, &slot.ring_tone_tex_bg, &[]);
                rp.draw(0..22, 0..self.n_ring_trails);
                if pack.mask_b != 0 {
                    rp.set_bind_group(0, &slot.ring_tone_core_pts_bg, &[]);
                    rp.draw(0..22, 0..self.n_ring_trails);
                }
            }
        }

        // 6. optional GPU BGRA8 -> BT.709 NV12 conversion + staging copy
        if use_nv12 {
            {
                let ts_writes = slot.ts_query_set.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: None,
                    end_of_pass_write_index: Some(1),
                });
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("bgra_to_nv12"),
                    timestamp_writes: ts_writes,
                });
                cp.set_pipeline(&self.nv12_pipe);
                cp.set_bind_group(0, &slot.nv12_bg, &[]);
                cp.dispatch_workgroups((a.width / 4 + 15) / 16, (a.height / 2 + 7) / 8, 1);
            }
            if do_readback {
                enc.copy_buffer_to_buffer(&slot.nv12_buf, 0, &slot.readback_buf, 0, slot.readback_bytes as u64);
            }
        } else if do_readback {
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &slot.ldr_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &slot.readback_buf,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(slot.bgra_padded_bpr),
                        rows_per_image: Some(a.height),
                    },
                },
                wgpu::Extent3d { width: a.width, height: a.height, depth_or_array_layers: 1 },
            );
        }

        if let (Some(qs), Some(rb), Some(sb)) = (&slot.ts_query_set, &slot.ts_resolve_buf, &slot.ts_readback_buf) {
            enc.resolve_query_set(qs, 0..2, rb, 0);
            enc.copy_buffer_to_buffer(rb, 0, sb, 0, 16);
        }

        self.queue.submit(Some(enc.finish()));
        pack.lens_state
    }
}

// ============================================================================
// drsp1: universal scene protocol on wgpu
//
// the stream is one storage buffer; each kind segment is one instanced draw whose instance index is the
// record index. light adds in a float target in any order; absorbers leave depth moments in a quarter-size
// target that every emitter reads in its vertex stage.
// ============================================================================

/// marker line inside shaders.wgsl: the text before it is the aquarius-legacy module, the text after it the drsp1 module
pub const D1_WGSL_MARKER: &str = "// ==== drsp1 module ====";

pub fn d1_wgsl() -> &'static str {
    include_str!("shaders.wgsl").split_once(D1_WGSL_MARKER).expect("drsp1 module marker").1
}

pub struct D1Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    pub backend_name: String,
    pub has_timestamps: bool,
    pub timestamp_period_ns: f32,
    pub spec_sha: String,
    pub compile_s: f64,
    pub acc_fmt: wgpu::TextureFormat,
    pub prim_buf: wgpu::Buffer,
    pub first: [u32; 4],
    pub kind_count: [u32; 4],
    pub trail_verts: u32,
    pub arc_verts: u32,
    pub adv_pipe: wgpu::ComputePipeline,
    pub cmp_pipe: wgpu::ComputePipeline,
    pub bnd_pipe: wgpu::ComputePipeline,
    pub point_pipe: wgpu::RenderPipeline,
    pub curve_pipe: wgpu::RenderPipeline,
    pub point_ext_pipe: wgpu::RenderPipeline,
    pub curve_ext_pipe: wgpu::RenderPipeline,
    pub bright_pipe: wgpu::RenderPipeline,
    pub down_pipe: wgpu::RenderPipeline,
    pub up_pipe: wgpu::RenderPipeline,
    pub tone_pipe: wgpu::RenderPipeline,
    pub samp: wgpu::Sampler,
}

impl D1Gpu {
    pub fn accumulation(&self) -> &'static str {
        if self.acc_fmt == wgpu::TextureFormat::Rgba32Float { "rgba32float" } else { "rgba16float" }
    }
}

pub struct D1Slot {
    pub w: u32,
    pub h: u32,
    pub mw: u32,
    pub mh: u32,
    pub ext_on: bool,
    pub bloom_w: Vec<f32>,
    pub u_buf: wgpu::Buffer,
    pub u_ext_buf: wgpu::Buffer,
    pub acc_view: wgpu::TextureView,
    pub mom_view: wgpu::TextureView,
    pub bl_views: Vec<wgpu::TextureView>,
    pub ldr_tex: wgpu::Texture,
    pub ldr_view: wgpu::TextureView,
    pub readback_buf: wgpu::Buffer,
    pub bgra_padded_bpr: u32,
    pub point_bg: wgpu::BindGroup,
    pub curve_bg: wgpu::BindGroup,
    pub point_ext_bg: wgpu::BindGroup,
    pub curve_ext_bg: wgpu::BindGroup,
    pub bright_bg: wgpu::BindGroup,
    pub down_bgs: Vec<wgpu::BindGroup>,
    pub up_bgs: Vec<wgpu::BindGroup>,
    pub tone_bg: wgpu::BindGroup,
    pub ts_query_set: Option<wgpu::QuerySet>,
    pub ts_resolve_buf: Option<wgpu::Buffer>,
    pub ts_readback_buf: Option<wgpu::Buffer>,
}

fn d1_blend(mode: u32) -> Option<wgpu::BlendState> {
    use wgpu::{BlendComponent, BlendFactor, BlendOperation, BlendState};
    match mode {
        // additive: light adds, in any order
        1 => Some(BlendState {
            color: BlendComponent { src_factor: BlendFactor::One, dst_factor: BlendFactor::One, operation: BlendOperation::Add },
            alpha: BlendComponent { src_factor: BlendFactor::One, dst_factor: BlendFactor::One, operation: BlendOperation::Add },
        }),
        // weighted accumulate: dst * constant + src
        2 => Some(BlendState {
            color: BlendComponent { src_factor: BlendFactor::One, dst_factor: BlendFactor::Constant, operation: BlendOperation::Add },
            alpha: BlendComponent { src_factor: BlendFactor::Zero, dst_factor: BlendFactor::One, operation: BlendOperation::Add },
        }),
        _ => None,
    }
}

impl D1Gpu {
    /// `accum` is the requested accumulation depth in bits per channel: 32 takes a 32-bit float target where the
    /// adapter blends into one, 16 takes the half-float target every adapter blends into.
    pub fn init(pack: &D1Pack, accum: u32) -> Self {
        let t0 = std::time::Instant::now();
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .expect("no Vulkan/Metal GPU adapter found");
        let info = adapter.get_info();
        let has_ts = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let mut req_feat = wgpu::Features::empty();
        if has_ts {
            req_feat |= wgpu::Features::TIMESTAMP_QUERY;
        }
        // hundreds of small additions onto one bright pixel need more than the eleven mantissa bits of a half float,
        // so the emission pass accumulates in 32-bit float wherever the adapter blends and filters that format
        let f32_caps = adapter.get_texture_format_features(wgpu::TextureFormat::Rgba32Float);
        let f32_ok = adapter.features().contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
            && f32_caps.flags.contains(wgpu::TextureFormatFeatureFlags::BLENDABLE | wgpu::TextureFormatFeatureFlags::FILTERABLE)
            && f32_caps.allowed_usages.contains(wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING);
        let acc_fmt = if accum != 16 && f32_ok { wgpu::TextureFormat::Rgba32Float } else { wgpu::TextureFormat::Rgba16Float };
        if acc_fmt == wgpu::TextureFormat::Rgba32Float {
            req_feat |= wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
        }
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("denserender_drsp1"),
                required_features: req_feat,
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .expect("request_device failed");

        let wgsl_src = d1_wgsl();
        let spec_sha = sha256_hex(wgsl_src.as_bytes());
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("drsp1_shaders"),
            source: wgpu::ShaderSource::Wgsl(wgsl_src.into()),
        });
        let make_cp = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let make_rp = |vs: &str, fs: &str, fmt: wgpu::TextureFormat, blend: u32, topo: wgpu::PrimitiveTopology| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fs),
                layout: None,
                vertex: wgpu::VertexState { module: &shader, entry_point: Some(vs), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState { format: fmt, blend: d1_blend(blend), write_mask: wgpu::ColorWrites::ALL })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology: topo,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };
        let hdr = wgpu::TextureFormat::Rgba16Float;
        let ldr = wgpu::TextureFormat::Bgra8Unorm;
        let tri = wgpu::PrimitiveTopology::TriangleList;
        let strip = wgpu::PrimitiveTopology::TriangleStrip;
        let adv_pipe = make_cp("d1_advance");
        let cmp_pipe = make_cp("d1_compose");
        let bnd_pipe = make_cp("d1_boundary");
        let point_pipe = make_rp("d1_point_vs", "d1_point_fs", acc_fmt, 1, strip);
        let curve_pipe = make_rp("d1_curve_vs", "d1_curve_fs", acc_fmt, 1, strip);
        let point_ext_pipe = make_rp("d1_point_vs", "d1_point_ext_fs", hdr, 1, strip);
        let curve_ext_pipe = make_rp("d1_curve_vs", "d1_curve_ext_fs", hdr, 1, strip);
        let bright_pipe = make_rp("d1_fs_vs", "d1_bright_fs", hdr, 0, tri);
        let down_pipe = make_rp("d1_fs_vs", "d1_down_fs", hdr, 0, tri);
        let up_pipe = make_rp("d1_fs_vs", "d1_up_fs", hdr, 2, tri);
        let tone_pipe = make_rp("d1_fs_vs", "d1_tone_fs", ldr, 0, tri);
        let samp = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let prim_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("drsp1_primitives"),
            contents: cast_slice(&pack.prims),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let ts_period = queue.get_timestamp_period();
        Self {
            device,
            queue,
            adapter_name: info.name,
            backend_name: format!("{:?}", info.backend),
            has_timestamps: has_ts,
            timestamp_period_ns: ts_period,
            spec_sha,
            compile_s: t0.elapsed().as_secs_f64(),
            acc_fmt,
            prim_buf,
            first: [pack.first[0] as u32, pack.first[1] as u32, pack.first[2] as u32, pack.first[3] as u32],
            kind_count: [
                pack.hdr.kind_count[0] as u32,
                pack.hdr.kind_count[1] as u32,
                pack.hdr.kind_count[2] as u32,
                pack.hdr.kind_count[3] as u32,
            ],
            trail_verts: 2 * pack.hdr.trail_samples,
            arc_verts: 2 * pack.hdr.arc_samples,
            adv_pipe,
            cmp_pipe,
            bnd_pipe,
            point_pipe,
            curve_pipe,
            point_ext_pipe,
            curve_ext_pipe,
            bright_pipe,
            down_pipe,
            up_pipe,
            tone_pipe,
            samp,
        }
    }

    pub fn make_slot(&self, w: u32, h: u32, ext_on: bool, bloom_w: Vec<f32>) -> D1Slot {
        let mk_buf = |size: u64, usage: wgpu::BufferUsages| {
            self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size, usage, mapped_at_creation: false })
        };
        let hdr = wgpu::TextureFormat::Rgba16Float;
        let (mw, mh) = ((w / 4).max(1), (h / 4).max(1));
        let u_sz = std::mem::size_of::<D1U>() as u64;
        let u_buf = mk_buf(u_sz, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let u_ext_buf = mk_buf(u_sz, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let (_, acc_view) = make_tex(&self.device, w, h, self.acc_fmt, false);
        let (_, mom_view) = make_tex(&self.device, mw, mh, hdr, false);
        let (_, rest_view) = make_tex(&self.device, 1, 1, hdr, false);
        let nb = bloom_w.len();
        let mut bl_views = Vec::with_capacity(nb);
        for i in 0..nb {
            let (_, v) = make_tex(&self.device, (w >> (i + 1)).max(1), (h >> (i + 1)).max(1), hdr, false);
            bl_views.push(v);
        }
        let (ldr_tex, ldr_view) = make_tex(&self.device, w, h, wgpu::TextureFormat::Bgra8Unorm, true);
        let bgra_padded_bpr = ((w * 4 + 255) / 256) * 256;
        let readback_buf = mk_buf(bgra_padded_bpr as u64 * h as u64, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);

        let scene_bg = |pipe: &wgpu::RenderPipeline, ub: &wgpu::Buffer, mom: &wgpu::TextureView| {
            self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.prim_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: ub.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(mom) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&self.samp) },
                ],
            })
        };
        // the emission pass reads the moments of the extinction pass; the extinction pass reads the resting texel
        let seen = if ext_on { &mom_view } else { &rest_view };
        let point_bg = scene_bg(&self.point_pipe, &u_buf, seen);
        let curve_bg = scene_bg(&self.curve_pipe, &u_buf, seen);
        let point_ext_bg = scene_bg(&self.point_ext_pipe, &u_ext_buf, &rest_view);
        let curve_ext_bg = scene_bg(&self.curve_ext_pipe, &u_ext_buf, &rest_view);

        let bright_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.bright_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&acc_view) },
                wgpu::BindGroupEntry { binding: 4, resource: u_buf.as_entire_binding() },
            ],
        });
        let mut down_bgs = Vec::new();
        let mut up_bgs = Vec::new();
        for i in 1..nb {
            down_bgs.push(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.down_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.samp) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&bl_views[i - 1]) },
                ],
            }));
            // the coarsest level enters with its own weight; every other level is weighted as the destination
            let src_w = if i == nb - 1 { bloom_w[nb - 1] } else { 1.0 };
            let kbuf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("d1_k"),
                contents: cast_slice(&[src_w, 0.0f32, 0.0, 0.0]),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            up_bgs.push(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.up_pipe.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.samp) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&bl_views[i]) },
                    wgpu::BindGroupEntry { binding: 5, resource: kbuf.as_entire_binding() },
                ],
            }));
        }
        let tone_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.tone_pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Sampler(&self.samp) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&acc_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&bl_views[0]) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(seen) },
                wgpu::BindGroupEntry { binding: 4, resource: u_buf.as_entire_binding() },
            ],
        });
        let (ts_query_set, ts_resolve_buf, ts_readback_buf) = if self.has_timestamps {
            let qs = self.device.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: 2 });
            let rbuf = mk_buf(16, wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
            let sbuf = mk_buf(16, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
            (Some(qs), Some(rbuf), Some(sbuf))
        } else {
            (None, None, None)
        };
        D1Slot {
            w, h, mw, mh, ext_on, bloom_w, u_buf, u_ext_buf, acc_view, mom_view, bl_views, ldr_tex, ldr_view, readback_buf,
            bgra_padded_bpr, point_bg, curve_bg, point_ext_bg, curve_ext_bg, bright_bg, down_bgs, up_bgs, tone_bg,
            ts_query_set, ts_resolve_buf, ts_readback_buf,
        }
    }

    // the four kind segments of the stream, each one instanced draw; the instance index is the record index
    fn draw_scene<'a>(&'a self, rp: &mut wgpu::RenderPass<'a>, pp: &'a wgpu::RenderPipeline, pbg: &'a wgpu::BindGroup,
                      cp: &'a wgpu::RenderPipeline, cbg: &'a wgpu::BindGroup) {
        rp.set_pipeline(pp);
        rp.set_bind_group(0, pbg, &[]);
        if self.kind_count[0] > 0 {
            rp.draw(0..4, self.first[0]..self.first[0] + self.kind_count[0]);
        }
        if self.kind_count[3] > 0 {
            rp.draw(0..4, self.first[3]..self.first[3] + self.kind_count[3]);
        }
        rp.set_pipeline(cp);
        rp.set_bind_group(0, cbg, &[]);
        if self.kind_count[1] > 0 {
            rp.draw(0..self.trail_verts, self.first[1]..self.first[1] + self.kind_count[1]);
        }
        if self.kind_count[2] > 0 {
            rp.draw(0..self.arc_verts, self.first[2]..self.first[2] + self.kind_count[2]);
        }
    }

    /// one frame: extinction moments, emission, bloom pyramid, film curve, and the copy to the readback buffer
    pub fn submit_frame(&self, slot: &D1Slot, u: &D1U, u_ext: &D1U, do_readback: bool) {
        self.queue.write_buffer(&slot.u_buf, 0, bytemuck::bytes_of(u));
        self.queue.write_buffer(&slot.u_ext_buf, 0, bytemuck::bytes_of(u_ext));
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        let clear = wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 0.0 }), store: wgpu::StoreOp::Store };
        let load = wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store };
        let ts_begin = |on: bool| {
            if on {
                slot.ts_query_set.as_ref().map(|qs| wgpu::RenderPassTimestampWrites {
                    query_set: qs,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: None,
                })
            } else {
                None
            }
        };
        if slot.ext_on {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("d1_extinction"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &slot.mom_view, resolve_target: None, ops: clear })],
                timestamp_writes: ts_begin(true),
                ..Default::default()
            });
            self.draw_scene(&mut rp, &self.point_ext_pipe, &slot.point_ext_bg, &self.curve_ext_pipe, &slot.curve_ext_bg);
        }
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("d1_emission"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &slot.acc_view, resolve_target: None, ops: clear })],
                timestamp_writes: ts_begin(!slot.ext_on),
                ..Default::default()
            });
            self.draw_scene(&mut rp, &self.point_pipe, &slot.point_bg, &self.curve_pipe, &slot.curve_bg);
        }
        let nb = slot.bl_views.len();
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("d1_bright"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &slot.bl_views[0], resolve_target: None, ops: clear })],
                ..Default::default()
            });
            rp.set_pipeline(&self.bright_pipe);
            rp.set_bind_group(0, &slot.bright_bg, &[]);
            rp.draw(0..3, 0..1);
        }
        for i in 1..nb {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("d1_down"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &slot.bl_views[i], resolve_target: None, ops: clear })],
                ..Default::default()
            });
            rp.set_pipeline(&self.down_pipe);
            rp.set_bind_group(0, &slot.down_bgs[i - 1], &[]);
            rp.draw(0..3, 0..1);
        }
        for i in (1..nb).rev() {
            let dst_w = slot.bloom_w[i - 1] as f64;
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("d1_up"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &slot.bl_views[i - 1], resolve_target: None, ops: load })],
                ..Default::default()
            });
            rp.set_pipeline(&self.up_pipe);
            rp.set_bind_group(0, &slot.up_bgs[i - 1], &[]);
            rp.set_blend_constant(wgpu::Color { r: dst_w, g: dst_w, b: dst_w, a: 1.0 });
            rp.draw(0..3, 0..1);
        }
        {
            let ts_end = slot.ts_query_set.as_ref().map(|qs| wgpu::RenderPassTimestampWrites {
                query_set: qs,
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: Some(1),
            });
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("d1_tone"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment { view: &slot.ldr_view, resolve_target: None, ops: clear })],
                timestamp_writes: ts_end,
                ..Default::default()
            });
            rp.set_pipeline(&self.tone_pipe);
            rp.set_bind_group(0, &slot.tone_bg, &[]);
            rp.draw(0..3, 0..1);
        }
        if do_readback {
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo { texture: &slot.ldr_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                wgpu::TexelCopyBufferInfo {
                    buffer: &slot.readback_buf,
                    layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(slot.bgra_padded_bpr), rows_per_image: Some(slot.h) },
                },
                wgpu::Extent3d { width: slot.w, height: slot.h, depth_or_array_layers: 1 },
            );
        }
        if let (Some(qs), Some(rb), Some(sb)) = (&slot.ts_query_set, &slot.ts_resolve_buf, &slot.ts_readback_buf) {
            enc.resolve_query_set(qs, 0..2, rb, 0);
            enc.copy_buffer_to_buffer(rb, 0, sb, 0, 16);
        }
        self.queue.submit(Some(enc.finish()));
    }
}
