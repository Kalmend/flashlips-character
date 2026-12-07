# Blendshape Lip-Sync Documentation

## 📖 Essential Reading

**Start here if you're working with frame indexing, splits, or Stage 2 training:**

### [frame_indexing_guide.md](frame_indexing_guide.md) ⭐ **READ THIS FIRST**
Explains the critical concept of temporal gaps and how Stage 1 vs Stage 2 handle frame indexing differently. Essential for understanding why certain bugs occur.

**Key topics:**
- Why saved images [0,1,2,3] don't guarantee temporal continuity
- How source_indices maps saved images to original video frames
- Why Stage 1 uses random splits but Stage 2 needs temporal splits
- Common bugs and how to avoid them

---

## 📚 Complete Documentation

### Pipeline and Architecture
- **[complete_pipeline_explanation.md](complete_pipeline_explanation.md)** - Full walkthrough of data preparation and training
- **[chunk_sampling_strategies.md](chunk_sampling_strategies.md)** - Stage 2 chunk sampling approaches

### Frame Indexing
- **[frame_indexing_guide.md](frame_indexing_guide.md)** ⭐ - **Primary reference** for all indexing questions
- [stage2_split_solution.md](stage2_split_solution.md) - Stage 2 split implementation details

### Design and Research
- **[Design decisions/](Design%20decisions/)** - Architecture decisions and rationale
- **[models/](models/)** - Model architecture documentation
- **[research/](research/)** - Research notes and papers
- **[ai_analysis/](ai_analysis/)** - AI-assisted analysis and insights

---

## 🚀 Quick Start

### New to the project?
1. Read [frame_indexing_guide.md](frame_indexing_guide.md) to understand data indexing
2. Read [complete_pipeline_explanation.md](complete_pipeline_explanation.md) for the full pipeline
3. Check [Design decisions/](Design%20decisions/) for architecture rationale

### Debugging Stage 2 training issues?
1. Check [frame_indexing_guide.md](frame_indexing_guide.md) - temporal gap section
2. Run the temporal continuity check from the guide
3. Verify you're using Stage 2 splits (not Stage 1)

### Working on chunk sampling?
1. See [chunk_sampling_strategies.md](chunk_sampling_strategies.md) for different approaches
2. Check [frame_indexing_guide.md](frame_indexing_guide.md) for continuity requirements

---

## 📝 Documentation Status

| Document | Status | Notes |
|----------|--------|-------|
| frame_indexing_guide.md | ✅ Current | Primary reference for indexing |
| complete_pipeline_explanation.md | ✅ Current | Full pipeline walkthrough |
| chunk_sampling_strategies.md | ✅ Current | Chunk sampling strategies |
| stage2_split_solution.md | ✅ Current | Stage 2 split implementation details |

---

## 🤝 Contributing

When updating documentation:
- Keep [frame_indexing_guide.md](frame_indexing_guide.md) as the single source of truth for indexing concepts
- Update this README when adding new major documentation
- Keep historical docs minimal and focused on implementation details
