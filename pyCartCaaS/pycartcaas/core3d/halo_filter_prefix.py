"""Size the background filter's first packet from observed temporal differences."""
from .halo_exact_prefix import ExactPrefixFace


class FilterPrefixFace(ExactPrefixFace):
    def _setup_frames(self):
        super()._setup_frames()
        self.previous_pair=None

    def _capacity_seeds(self):
        if self.previous_pair is None:
            return None,None
        # Both endpoints know both signed lengths. A large frame against the
        # initial all-zero history is unrepresentative of a temporal update.
        return tuple(min(abs(new),abs(old)) for new,old in
                     zip((self.previous_tx,self.previous_rx),self.previous_pair))

    def _publish_sizes(self,tx,rx):
        if self.previous_tx is not None:
            self.previous_pair=(self.previous_tx,self.previous_rx)
        super()._publish_sizes(tx,rx)
